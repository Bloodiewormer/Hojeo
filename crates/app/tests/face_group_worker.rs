// Fixtures are created in temp dirs, never inside a real library root.
#![allow(clippy::disallowed_methods)]

use app::face_group_worker::{FaceGroupEvent, FaceGroupWorker, FaceRead, face_crop};
use app::worker::{IndexEvent, IndexWorker};
use catalog::{AssetId, Catalog, DetectedFace, EMBEDDING_DIM, FaceDetail, SIGLIP2_MODEL_ID};
use fsguard::{DestPath, LibraryRoot, ensure_writable};
use image::{ImageBuffer, Rgba};
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::SystemTime;

struct Library {
    _tmp: tempfile::TempDir,
    root: LibraryRoot,
    db: PathBuf,
    files: Vec<PathBuf>,
    assets: Vec<AssetId>,
}

impl Library {
    fn db(&self) -> DestPath {
        ensure_writable(&self.db, std::slice::from_ref(&self.root)).unwrap()
    }

    fn originals(&self) -> Vec<(Vec<u8>, SystemTime)> {
        self.files
            .iter()
            .map(|p| {
                let modified = fs::metadata(p).unwrap().modified().unwrap();
                (fs::read(p).unwrap(), modified)
            })
            .collect()
    }

    fn roots(&self) -> Vec<PathBuf> {
        vec![self.root.as_path().to_path_buf()]
    }

    fn grouped(&self) -> Vec<bool> {
        let cat = Catalog::open(&self.db()).unwrap();
        self.assets
            .iter()
            .map(|a| cat.asset_face_details(*a).unwrap()[0].person_id.is_some())
            .collect()
    }
}

/// Three indexed photos with one clear face each; the one at `broken` stops being decodable.
fn library(broken: Option<usize>) -> Library {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("library");
    fs::create_dir_all(&dir).unwrap();
    let files: Vec<PathBuf> = (0..3).map(|i| dir.join(format!("{i}.png"))).collect();
    for (i, path) in files.iter().enumerate() {
        if broken == Some(i) {
            fs::write(path, b"not an image").unwrap();
        } else {
            ImageBuffer::from_pixel(16, 12, Rgba([i as u8 * 80, 100, 100, 255]))
                .save(path)
                .unwrap();
        }
    }

    let root = LibraryRoot::new(&dir).unwrap();
    let data = tmp.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let db = data.join("catalog.sqlite");

    let mut lib = Library {
        _tmp: tmp,
        root,
        db,
        files,
        assets: Vec::new(),
    };
    let indexer = IndexWorker::start(lib.db(), vec![LibraryRoot::new(&dir).unwrap()], None);
    while let Ok(ev) = indexer.recv() {
        if let IndexEvent::Finished { .. } = ev {
            break;
        }
    }

    let mut cat = Catalog::open(&lib.db()).unwrap();
    for path in &lib.files {
        let asset = cat
            .asset_of(&dunce::canonicalize(path).unwrap())
            .unwrap()
            .unwrap();
        cat.save_vision_result(
            asset,
            SIGLIP2_MODEL_ID,
            &vec![0.0; EMBEDDING_DIM],
            &[DetectedFace::new([10.0, 10.0, 100.0, 100.0], 0.95)],
        )
        .unwrap();
        lib.assets.push(asset);
    }
    lib
}

fn embedding() -> [f32; 128] {
    let mut e = [0.0; 128];
    e[0] = 1.0;
    e
}

fn read() -> Result<FaceRead, String> {
    Ok((embedding(), None))
}

fn run(worker: FaceGroupWorker) -> FaceGroupEvent {
    let mut last = None;
    while let Ok(ev) = worker.recv() {
        last = Some(ev);
    }
    last.unwrap()
}

#[test]
fn groups_faces_reporting_progress_and_skips_unreadable_photos() {
    let lib = library(Some(1));
    let before = lib.originals();

    let worker = FaceGroupWorker::start_with_loader(
        lib.db(),
        || Ok(|_: &image::RgbImage, _: &FaceDetail| read()),
        None,
    );
    let mut events = Vec::new();
    while let Ok(ev) = worker.recv() {
        events.push(ev);
    }

    let mut expected: Vec<FaceGroupEvent> = (0..=3)
        .map(|done| FaceGroupEvent::Progress { done, total: 3 })
        .collect();
    expected.push(FaceGroupEvent::Finished {
        stopped: false,
        total: 3,
        grouped_faces: 2,
        grouped_photos: 2,
        unreadable_photos: 1,
    });
    assert_eq!(events, expected);
    assert_eq!(lib.grouped(), [true, false, true]);
    assert_eq!(before, lib.originals());
}

#[test]
fn stops_after_the_current_photo_when_cancelled() {
    let lib = library(None);
    let (started_tx, started_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();

    let worker = FaceGroupWorker::start_with_loader(
        lib.db(),
        move || {
            Ok(move |_: &image::RgbImage, _: &FaceDetail| {
                started_tx.send(()).unwrap();
                resume_rx.recv().unwrap();
                read()
            })
        },
        None,
    );
    started_rx.recv().unwrap();
    worker.cancel();
    resume_tx.send(()).unwrap();

    let mut last = None;
    while let Ok(ev) = worker.recv() {
        last = Some(ev);
    }
    assert_eq!(
        last,
        Some(FaceGroupEvent::Finished {
            stopped: true,
            total: 3,
            grouped_faces: 1,
            grouped_photos: 1,
            unreadable_photos: 0,
        })
    );
    assert_eq!(lib.grouped(), [true, false, false]);
}

#[test]
fn stored_only_never_opens_the_photos_still_missing_an_embedding() {
    // The third photo cannot be decoded: any attempt to read it would be counted as unreadable.
    let lib = library(Some(2));
    {
        let mut cat = Catalog::open(&lib.db()).unwrap();
        for asset in &lib.assets[..2] {
            let face = cat.asset_face_details(*asset).unwrap()[0].id;
            cat.group_face(face, &embedding(), 0.5).unwrap();
        }
        cat.reset_automatic_face_grouping().unwrap();
    }
    let before = lib.originals();

    let worker = FaceGroupWorker::start_stored_only(lib.db(), None);
    let mut events = Vec::new();
    while let Ok(ev) = worker.recv() {
        events.push(ev);
    }

    let mut expected: Vec<FaceGroupEvent> = (0..=2)
        .map(|done| FaceGroupEvent::Progress { done, total: 2 })
        .collect();
    expected.push(FaceGroupEvent::Finished {
        stopped: false,
        total: 2,
        grouped_faces: 2,
        grouped_photos: 2,
        unreadable_photos: 0,
    });
    assert_eq!(events, expected);
    assert_eq!(lib.grouped(), [true, true, false]);
    let cat = Catalog::open(&lib.db()).unwrap();
    assert!(!cat.asset_face_details(lib.assets[2]).unwrap()[0].has_embedding);
    assert_eq!(before, lib.originals());
}

#[test]
fn regroups_stored_embeddings_without_loading_the_model() {
    let lib = library(None);
    let run = |worker: FaceGroupWorker| {
        let mut last = None;
        while let Ok(ev) = worker.recv() {
            last = Some(ev);
        }
        last
    };
    run(FaceGroupWorker::start_with_loader(
        lib.db(),
        || Ok(|_: &image::RgbImage, _: &FaceDetail| read()),
        None,
    ));
    Catalog::open(&lib.db())
        .unwrap()
        .reset_automatic_face_grouping()
        .unwrap();
    assert_eq!(lib.grouped(), [false, false, false]);
    let before = lib.originals();

    type Embed = fn(&image::RgbImage, &FaceDetail) -> Result<FaceRead, String>;
    let last = run(FaceGroupWorker::start_with_loader(
        lib.db(),
        || -> Result<Embed, String> { panic!("el modelo no hace falta") },
        None,
    ));

    assert_eq!(
        last,
        Some(FaceGroupEvent::Finished {
            stopped: false,
            total: 3,
            grouped_faces: 3,
            grouped_photos: 3,
            unreadable_photos: 0,
        })
    );
    assert_eq!(lib.grouped(), [true, true, true]);
    assert_eq!(before, lib.originals());
}

#[test]
fn faces_are_read_from_a_large_decode_and_only_clear_human_ones_are_grouped() {
    let lib = library(None);
    // The first photo is far larger than the detection decode; the others stay at 16x12.
    ImageBuffer::from_pixel(1280, 960, Rgba([10u8, 100, 100, 255]))
        .save(&lib.files[0])
        .unwrap();
    {
        let mut cat = Catalog::open(&lib.db()).unwrap();
        let landmarks = [[20.0, 30.0]; 5];
        for (i, side) in [40.0, 100.0, 40.0].into_iter().enumerate() {
            let face = DetectedFace::with_landmarks(
                [10.0, 10.0, 10.0 + side, 10.0 + side],
                0.95,
                landmarks,
            );
            cat.save_vision_result(
                lib.assets[i],
                SIGLIP2_MODEL_ID,
                &vec![0.0; EMBEDDING_DIM],
                &[face],
            )
            .unwrap();
        }
    }
    let before = lib.originals();
    let (seen_tx, seen) = mpsc::channel();
    let dog = lib.assets[1];

    run(FaceGroupWorker::start_with_loader(
        lib.db(),
        move || {
            Ok(move |img: &image::RgbImage, face: &FaceDetail| {
                seen_tx
                    .send((img.width(), face.bbox, face.landmarks[0]))
                    .unwrap();
                let margin = (face.asset_id == dog).then_some(-0.1);
                Ok((embedding(), margin))
            })
        },
        None,
    ));

    // 1280 against the 640 the face was detected in: twice the coordinates.
    assert_eq!(
        seen.recv().unwrap(),
        (1280, [20.0, 20.0, 100.0, 100.0], [40.0, 60.0])
    );
    assert_eq!(
        seen.recv().unwrap(),
        (16, [10.0, 10.0, 110.0, 110.0], [20.0, 30.0])
    );
    // 80 px in the large decode is enough; a non-human and a 40 px face are not grouped.
    assert_eq!(lib.grouped(), [true, false, false]);
    let cat = Catalog::open(&lib.db()).unwrap();
    assert!(cat.asset_face_details(dog).unwrap()[0].has_embedding);
    assert!(!cat.has_ungrouped_face_embeddings().unwrap());
    assert!(
        cat.assets_with_faces_needing_embeddings()
            .unwrap()
            .is_empty()
    );
    assert_eq!(before, lib.originals());
}

/// The library as an earlier version left it: every face in a group, with an outdated embedding.
/// The first two share an untouched person; the third is in a named one.
fn grouped_by_an_earlier_version(lib: &Library) -> [catalog::PersonId; 2] {
    let mut cat = Catalog::open(&lib.db()).unwrap();
    let faces: Vec<i64> = lib
        .assets
        .iter()
        .map(|a| cat.asset_face_details(*a).unwrap()[0].id)
        .collect();
    let blob = cat
        .group_face(faces[0], &embedding(), 0.5)
        .unwrap()
        .unwrap();
    assert_eq!(
        cat.group_face(faces[1], &embedding(), 0.5).unwrap(),
        Some(blob)
    );
    let mut other = [0.0; 128];
    other[1] = 1.0;
    let ana = cat.group_face(faces[2], &other, 0.5).unwrap().unwrap();
    cat.rename_person(ana, Some("Ana")).unwrap();
    assert!(cat.has_outdated_face_embeddings().unwrap());
    [blob, ana]
}

#[test]
fn an_upgrade_keeps_the_persons_the_user_decided_on_and_regroups_the_rest() {
    let lib = library(None);
    let [_, ana] = grouped_by_an_earlier_version(&lib);
    let before = lib.originals();
    let (first, second) = (lib.assets[0], lib.assets[1]);
    let named = lib.assets[2];
    let (seen_tx, seen) = mpsc::channel();

    let finished = run(FaceGroupWorker::start_with_loader(
        lib.db(),
        move || {
            Ok(move |_: &image::RgbImage, face: &FaceDetail| {
                seen_tx.send(face.asset_id).unwrap();
                // The new embeddings tell the two faces of the old group apart, and the named
                // person's face now fails the human check.
                let mut e = [0.0; 128];
                e[if face.asset_id == first { 2 } else { 3 }] = 1.0;
                let margin = (face.asset_id != first && face.asset_id != second).then_some(-0.5);
                Ok((e, margin))
            })
        },
        None,
    ));

    assert_eq!(
        finished,
        FaceGroupEvent::Finished {
            stopped: false,
            total: 3,
            grouped_faces: 2,
            grouped_photos: 2,
            unreadable_photos: 0,
        }
    );
    // The kept person first, and every photo once.
    assert_eq!(seen.try_iter().collect::<Vec<_>>(), [named, first, second]);
    let cat = Catalog::open(&lib.db()).unwrap();
    let person = |a| cat.asset_face_details(a).unwrap()[0].person_id;
    assert_eq!(person(named), Some(ana));
    // Apart from the first, and with Ana: her centroid already was the new embedding.
    assert!(person(first).is_some_and(|p| p != ana));
    assert_eq!(person(second), Some(ana));
    assert_eq!(
        cat.list_persons_in_roots(true, &lib.roots()).unwrap().len(),
        2
    );
    assert!(!cat.has_outdated_face_embeddings().unwrap());
    assert_eq!(before, lib.originals());
}

#[test]
fn a_cancelled_upgrade_is_finished_by_the_next_run() {
    let lib = library(None);
    let [_, ana] = grouped_by_an_earlier_version(&lib);
    let (started_tx, started) = mpsc::channel();
    let (resume_tx, resume) = mpsc::channel::<()>();
    let worker = FaceGroupWorker::start_with_loader(
        lib.db(),
        move || {
            Ok(move |_: &image::RgbImage, _: &FaceDetail| {
                started_tx.send(()).unwrap();
                resume.recv().unwrap();
                read()
            })
        },
        None,
    );
    // Cancelled while reading the kept person's face, the first one.
    started.recv().unwrap();
    worker.cancel();
    resume_tx.send(()).unwrap();
    assert!(matches!(
        run(worker),
        FaceGroupEvent::Finished { stopped: true, .. }
    ));
    {
        let cat = Catalog::open(&lib.db()).unwrap();
        assert_eq!(lib.grouped(), [false, false, true]);
        // No outdated embedding is left to be grouped next to new ones.
        assert!(!cat.has_ungrouped_face_embeddings().unwrap());
        assert_eq!(
            cat.assets_with_faces_needing_embeddings().unwrap(),
            lib.assets[..2]
        );
    }

    run(FaceGroupWorker::start_with_loader(
        lib.db(),
        || Ok(|_: &image::RgbImage, _: &FaceDetail| read()),
        None,
    ));

    assert_eq!(lib.grouped(), [true, true, true]);
    let cat = Catalog::open(&lib.db()).unwrap();
    assert_eq!(
        cat.asset_face_details(lib.assets[2]).unwrap()[0].person_id,
        Some(ana)
    );
    assert!(
        cat.assets_with_faces_needing_embeddings()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_model_that_does_not_load_leaves_the_old_groups_alone() {
    let lib = library(None);
    grouped_by_an_earlier_version(&lib);
    type Embed = fn(&image::RgbImage, &FaceDetail) -> Result<FaceRead, String>;

    let finished = run(FaceGroupWorker::start_with_loader(
        lib.db(),
        || -> Result<Embed, String> { Err("sin modelo".into()) },
        None,
    ));

    assert!(matches!(finished, FaceGroupEvent::Failed(_)));
    assert_eq!(lib.grouped(), [true, true, true]);
}

#[test]
fn the_face_crop_is_a_square_inside_the_image() {
    let mut img = image::RgbImage::new(200, 100);
    img.put_pixel(0, 0, image::Rgb([255, 0, 0]));
    // 1.4 times the longer side of the box.
    assert_eq!(
        face_crop(&img, [80.0, 30.0, 110.0, 70.0]).dimensions(),
        (56, 56)
    );
    // Off the corner: moved inside, not cut.
    let corner = face_crop(&img, [-5.0, -5.0, 35.0, 35.0]);
    assert_eq!(corner.dimensions(), (56, 56));
    assert_eq!(corner.get_pixel(0, 0), &image::Rgb([255, 0, 0]));
    assert_eq!(
        face_crop(&img, [150.0, 0.0, 250.0, 100.0]).dimensions(),
        (100, 100)
    );
}

#[test]
fn an_upgrade_that_deletes_persons_tells_the_ui_to_forget_their_ids() {
    let lib = library(None);
    grouped_by_an_earlier_version(&lib);
    let worker = FaceGroupWorker::start_with_loader(
        lib.db(),
        || Ok(|_: &image::RgbImage, _: &FaceDetail| read()),
        None,
    );
    let events: Vec<_> = std::iter::from_fn(|| worker.recv().ok()).collect();
    let reset = events
        .iter()
        .position(|e| *e == FaceGroupEvent::PersonsReset)
        .expect("PersonsReset");
    // Before any new person can take a deleted id.
    assert!(
        events[..reset]
            .iter()
            .all(|e| matches!(e, FaceGroupEvent::Progress { done: 0, .. }))
    );
    // Nothing left to reset: no second notice.
    let events: Vec<_> = {
        let w = FaceGroupWorker::start_with_loader(
            lib.db(),
            || Ok(|_: &image::RgbImage, _: &FaceDetail| read()),
            None,
        );
        std::iter::from_fn(|| w.recv().ok()).collect()
    };
    assert!(!events.contains(&FaceGroupEvent::PersonsReset));
}
