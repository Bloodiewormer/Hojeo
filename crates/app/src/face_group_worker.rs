use crate::settings::OcrDevice;
use crate::vision_worker::{VISION_DECODE_MAX_PX, session_options};
use crate::worker::Notify;
use catalog::{AssetId, Catalog, FaceDetail, SFACE_SIMILARITY_THRESHOLD};
use fsguard::DestPath;
use image::RgbImage;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use vision::manifest::{SFACE_MODEL, SIGLIP2_TEXT, SIGLIP2_TOKENIZER, SIGLIP2_VISION};
use vision::{SessionOptions, SigLip2, SigLip2Vision};

/// Longest side of the decode faces are embedded from. They are detected at
/// [`VISION_DECODE_MAX_PX`], where most are too small to tell people apart.
pub const FACE_EMBED_MAX_PX: u32 = 2048;
/// Side of the square shown to SigLIP 2, relative to the longer side of the face box.
const FACE_CROP_SCALE: f32 = 1.4;

const HUMAN_PROMPTS: &[&str] = &[
    "a photo of a real human face",
    "a photo of a person's face",
    "a close-up photo of a real person",
];
const NOT_HUMAN_PROMPTS: &[&str] = &[
    "a dog's face",
    "a cat's face",
    "an animal",
    "a cartoon or anime character",
    "a drawing or illustration of a face",
    "a doll, statue or mask",
    "a landscape",
    "text or a screenshot",
];

/// What the models read in one face: its SFace embedding and, when SigLIP 2 is available, how
/// much more it looks like a human face than like something else.
pub type FaceRead = ([f32; 128], Option<f32>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaceGroupEvent {
    /// Steps done: one per stored face to group again and one per photo with faces to read.
    Progress {
        done: usize,
        total: usize,
    },
    /// Outdated faces left their groups and emptied persons were deleted: their ids may now be
    /// given to new persons, so ids remembered from before must be forgotten.
    PersonsReset,
    Finished {
        stopped: bool,
        total: usize,
        grouped_faces: usize,
        grouped_photos: usize,
        unreadable_photos: usize,
    },
    Failed(String),
}

/// Groups faces into persons on a dedicated background thread with its own SQLite connection:
/// the faces that already have an embedding (left by a regroup, no model needed) and, in a full
/// run, those whose embedding is missing or outdated. Originals are only decoded in memory.
pub struct FaceGroupWorker {
    cancel: Arc<AtomicBool>,
    rx: mpsc::Receiver<FaceGroupEvent>,
    join: Option<JoinHandle<()>>,
}

impl FaceGroupWorker {
    pub fn start(
        db: DestPath,
        models_dir: PathBuf,
        device: OcrDevice,
        notify: Option<Notify>,
    ) -> Self {
        Self::start_with_loader(db, move || load_models(&models_dir, device), notify)
    }

    /// Only groups again the faces that already have an embedding: it needs no model and opens no
    /// photo, so it can run without the user asking for their photos to be analyzed.
    pub fn start_stored_only(db: DestPath, notify: Option<Notify>) -> Self {
        type Read = fn(&RgbImage, &FaceDetail) -> Result<FaceRead, String>;
        Self::spawn(db, None::<fn() -> Result<Read, String>>, notify)
    }

    /// `load` runs on the worker thread, only when some face needs an embedding, and returns the
    /// function that reads one face from its decoded photo, with `bbox` and `landmarks` in the
    /// coordinates of that image. Tests inject a fake one.
    pub fn start_with_loader<L, E>(db: DestPath, load: L, notify: Option<Notify>) -> Self
    where
        L: FnOnce() -> Result<E, String> + Send + 'static,
        E: FnMut(&RgbImage, &FaceDetail) -> Result<FaceRead, String>,
    {
        Self::spawn(db, Some(load), notify)
    }

    /// Without `load`, only the stored phase runs.
    fn spawn<L, E>(db: DestPath, load: Option<L>, notify: Option<Notify>) -> Self
    where
        L: FnOnce() -> Result<E, String> + Send + 'static,
        E: FnMut(&RgbImage, &FaceDetail) -> Result<FaceRead, String>,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();

        let join = thread::spawn(move || {
            let emit = |ev: FaceGroupEvent| {
                let _ = tx.send(ev);
                if let Some(cb) = &notify {
                    cb();
                }
            };
            let last = match run(&db, load, &cancel_bg, &emit) {
                Ok(finished) => finished,
                Err(e) => FaceGroupEvent::Failed(e),
            };
            emit(last);
        });

        Self {
            cancel,
            rx,
            join: Some(join),
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn try_recv(&self) -> Option<FaceGroupEvent> {
        self.rx.try_recv().ok()
    }

    pub fn recv(&self) -> Result<FaceGroupEvent, mpsc::RecvError> {
        self.rx.recv()
    }
}

impl Drop for FaceGroupWorker {
    fn drop(&mut self) {
        self.cancel();
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

/// Loads SFace and, when its files are there, the SigLIP 2 check of what is not a human face.
fn load_models(
    models_dir: &Path,
    device: OcrDevice,
) -> Result<impl FnMut(&RgbImage, &FaceDetail) -> Result<FaceRead, String> + use<>, String> {
    if !models_dir.join(SFACE_MODEL).is_file() {
        return Err("falta el modelo SFace en la carpeta de modelos de visión".to_string());
    }
    let options = session_options(device);
    let mut sface = vision::SFace::load(models_dir, &options)?;
    let has_siglip = [SIGLIP2_VISION, SIGLIP2_TEXT, SIGLIP2_TOKENIZER]
        .iter()
        .all(|file| models_dir.join(file).is_file());
    // SigLIP 2 is optional here: if it fails to load, faces are grouped without the check.
    let mut human = has_siglip
        .then(|| HumanCheck::load(models_dir, &options).ok())
        .flatten();
    Ok(move |img: &RgbImage, face: &FaceDetail| {
        let embedding = sface.feature(&vision::align_face(img, &face.landmarks))?;
        let [x1, y1, x2, y2] = face.bbox;
        // Too small to be grouped anyway: not worth a SigLIP 2 run.
        let big_enough = (x2 - x1).min(y2 - y1) >= catalog::FACE_MIN_SRC_SIDE_PX;
        let margin = match &mut human {
            Some(check) if big_enough => check.margin(&face_crop(img, face.bbox)).ok(),
            _ => None,
        };
        Ok((embedding, margin))
    })
}

struct HumanCheck {
    vision: SigLip2Vision,
    human: Vec<Vec<f32>>,
    not_human: Vec<Vec<f32>>,
}

impl HumanCheck {
    /// Embeds the prompts once; the text model is dropped right after.
    fn load(models_dir: &Path, options: &SessionOptions) -> Result<Self, String> {
        let SigLip2 { vision, mut text } = SigLip2::load(models_dir, options)?;
        Ok(Self {
            vision,
            human: text.embed_texts(HUMAN_PROMPTS)?,
            not_human: text.embed_texts(NOT_HUMAN_PROMPTS)?,
        })
    }

    fn margin(&mut self, crop: &RgbImage) -> Result<f32, String> {
        let image = self.vision.embed_images(&[crop])?;
        let image = image.first().ok_or("SigLIP 2 no devolvió el recorte")?;
        let best = |texts: &[Vec<f32>]| {
            texts
                .iter()
                .map(|t| vision::cosine_similarity(image, t))
                .fold(f32::NEG_INFINITY, f32::max)
        };
        Ok(best(&self.human) - best(&self.not_human))
    }
}

/// The square around `bbox`, [`FACE_CROP_SCALE`] times its longer side, moved and shrunk as
/// needed to stay inside `img`.
pub fn face_crop(img: &RgbImage, bbox: [f32; 4]) -> RgbImage {
    let (width, height) = img.dimensions();
    let longer = (bbox[2] - bbox[0]).max(bbox[3] - bbox[1]);
    let side = (longer * FACE_CROP_SCALE)
        .round()
        .clamp(1.0, width.min(height) as f32) as u32;
    let start = |from: f32, to: f32, length: u32| {
        let centred = ((from + to - side as f32) / 2.0).round().max(0.0) as u32;
        centred.min(length - side)
    };
    let x = start(bbox[0], bbox[2], width);
    let y = start(bbox[1], bbox[3], height);
    image::imageops::crop_imm(img, x, y, side, side).to_image()
}

/// Moves `face` from the coordinates it was detected in to those of the decode of
/// [`FACE_EMBED_MAX_PX`] whose longest side is `longest`. The detection decode has that same
/// longest side, capped at [`VISION_DECODE_MAX_PX`].
fn scale_face(face: &mut FaceDetail, longest: u32) {
    let ratio = longest as f32 / longest.min(VISION_DECODE_MAX_PX) as f32;
    face.bbox = face.bbox.map(|v| v * ratio);
    face.landmarks = face.landmarks.map(|point| point.map(|v| v * ratio));
}

#[derive(Default)]
struct Tally {
    faces: usize,
    photos: HashSet<AssetId>,
}

impl Tally {
    fn group(&mut self, cat: &mut Catalog, face: i64, asset: AssetId, embedding: &[f32; 128]) {
        if cat
            .group_face(face, embedding, SFACE_SIMILARITY_THRESHOLD)
            .is_ok()
        {
            self.faces += 1;
            self.photos.insert(asset);
        }
    }
}

fn run<L, E>(
    db: &DestPath,
    load: Option<L>,
    cancel: &AtomicBool,
    emit: &dyn Fn(FaceGroupEvent),
) -> Result<FaceGroupEvent, String>
where
    L: FnOnce() -> Result<E, String>,
    E: FnMut(&RgbImage, &FaceDetail) -> Result<FaceRead, String>,
{
    let mut cat = Catalog::open(db).map_err(|e| e.to_string())?;
    let pending_error = |e| format!("no se pudieron buscar rostros pendientes: {e}");
    let mut read = None;
    if let Some(load) = load
        && !cat
            .assets_with_faces_needing_embeddings()
            .map_err(pending_error)?
            .is_empty()
    {
        read =
            Some(load().map_err(|e| format!("no se pudieron cargar los modelos de rostros: {e}"))?);
        // Only now that the models work: this takes faces out of their groups.
        if !cancel.load(Ordering::Relaxed)
            && cat
                .reset_outdated_face_grouping()
                .map_err(|e| format!("no se pudieron preparar los rostros: {e}"))?
        {
            emit(FaceGroupEvent::PersonsReset);
        }
    }
    let mut stored = cat.ungrouped_face_embeddings().map_err(pending_error)?;
    let assets: Vec<AssetId> = if read.is_some() {
        cat.assets_with_faces_needing_embeddings()
            .map_err(pending_error)?
    } else {
        Vec::new()
    };
    let total = stored.len() + assets.len();

    let mut done = 0;
    let mut stopped = false;
    let mut tally = Tally::default();
    let mut unreadable_photos = 0;
    // Faces read while kept persons still have outdated faces: grouped once none is left.
    let mut deferred = Vec::new();
    let mut assets = assets.into_iter().peekable();
    let mut grouped_stored = false;

    if total > 0 {
        emit(FaceGroupEvent::Progress { done, total });
    }
    let mut step = || {
        done += 1;
        emit(FaceGroupEvent::Progress { done, total });
    };

    loop {
        if cancel.load(Ordering::Relaxed) {
            stopped = assets.peek().is_some() || !stored.is_empty() || !deferred.is_empty();
            break;
        }
        let asset = assets.peek().copied();
        let faces = match asset {
            Some(asset) => cat.faces_needing_embeddings(asset).map_err(pending_error)?,
            None => Vec::new(),
        };
        // These come first in `assets`.
        let keeps_person = faces
            .iter()
            .any(|f| f.has_embedding && f.person_id.is_some());

        if !keeps_person && !grouped_stored {
            for (face, asset, embedding) in std::mem::take(&mut stored) {
                if cancel.load(Ordering::Relaxed) {
                    stopped = true;
                    break;
                }
                tally.group(&mut cat, face, asset, &embedding);
                step();
            }
            if stopped {
                break;
            }
            for (face, asset, embedding) in std::mem::take(&mut deferred) {
                tally.group(&mut cat, face, asset, &embedding);
            }
            grouped_stored = true;
            continue;
        }

        let (Some(asset), Some(read)) = (assets.next(), read.as_mut()) else {
            break;
        };
        if !faces.is_empty()
            && let Ok(Some(entry)) = cat.entry_for(asset)
        {
            match thumbs::decode(&entry.path, FACE_EMBED_MAX_PX) {
                Ok(img) => {
                    let img = img.to_rgb8();
                    for mut face in faces {
                        scale_face(&mut face, img.width().max(img.height()));
                        let Ok((embedding, margin)) = read(&img, &face) else {
                            continue;
                        };
                        let [x1, y1, x2, y2] = face.bbox;
                        let src_side = (x2 - x1).min(y2 - y1);
                        if !matches!(
                            cat.store_face_embedding(face.id, &embedding, src_side, margin),
                            Ok(true)
                        ) {
                            continue;
                        }
                        if grouped_stored {
                            tally.group(&mut cat, face.id, asset, &embedding);
                        } else {
                            deferred.push((face.id, asset, embedding));
                        }
                    }
                }
                Err(_) => unreadable_photos += 1,
            }
        }
        step();
    }

    Ok(FaceGroupEvent::Finished {
        stopped,
        total,
        grouped_faces: tally.faces,
        grouped_photos: tally.photos.len(),
        unreadable_photos,
    })
}
