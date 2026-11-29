use crate::settings::OcrDevice;
use crate::vision_worker::{VISION_DECODE_MAX_PX, session_options};
use crate::worker::Notify;
use catalog::{AssetId, Catalog, SFACE_SIMILARITY_THRESHOLD};
use fsguard::DestPath;
use image::RgbImage;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaceGroupEvent {
    /// Steps done: one per stored face to group again, then one per photo with faces pending.
    Progress {
        done: usize,
        total: usize,
    },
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
/// first the faces that already have an embedding (left by a regroup, no model needed), then the
/// rest, computing their embeddings. Originals are only decoded in memory.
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
        let load = move || {
            if !models_dir.join(vision::manifest::SFACE_MODEL).is_file() {
                return Err("falta el modelo SFace en la carpeta de modelos de visión".to_string());
            }
            let mut sface = vision::SFace::load(&models_dir, &session_options(device))?;
            Ok(move |img: &RgbImage, landmarks: &[[f32; 2]; 5]| {
                sface.feature(&vision::align_face(img, landmarks))
            })
        };
        Self::start_with_loader(db, load, notify)
    }

    /// Only groups again the faces that already have an embedding: it needs no model and opens no
    /// photo, so it can run without the user asking for their photos to be analyzed.
    pub fn start_stored_only(db: DestPath, notify: Option<Notify>) -> Self {
        type Embed = fn(&RgbImage, &[[f32; 2]; 5]) -> Result<[f32; 128], String>;
        Self::spawn(db, None::<fn() -> Result<Embed, String>>, notify)
    }

    /// `load` runs on the worker thread, only when some face needs an embedding, and returns the
    /// function that computes the embedding of one face. Tests inject a fake one.
    pub fn start_with_loader<L, E>(db: DestPath, load: L, notify: Option<Notify>) -> Self
    where
        L: FnOnce() -> Result<E, String> + Send + 'static,
        E: FnMut(&RgbImage, &[[f32; 2]; 5]) -> Result<[f32; 128], String>,
    {
        Self::spawn(db, Some(load), notify)
    }

    /// Without `load`, only the stored phase runs.
    fn spawn<L, E>(db: DestPath, load: Option<L>, notify: Option<Notify>) -> Self
    where
        L: FnOnce() -> Result<E, String> + Send + 'static,
        E: FnMut(&RgbImage, &[[f32; 2]; 5]) -> Result<[f32; 128], String>,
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

fn run<L, E>(
    db: &DestPath,
    load: Option<L>,
    cancel: &AtomicBool,
    emit: &dyn Fn(FaceGroupEvent),
) -> Result<FaceGroupEvent, String>
where
    L: FnOnce() -> Result<E, String>,
    E: FnMut(&RgbImage, &[[f32; 2]; 5]) -> Result<[f32; 128], String>,
{
    let mut cat = Catalog::open(db).map_err(|e| e.to_string())?;
    let pending_error = |e| format!("no se pudieron buscar rostros pendientes: {e}");
    let stored = cat.ungrouped_face_embeddings().map_err(pending_error)?;
    let assets: Vec<AssetId> = if load.is_some() {
        cat.assets_with_faces_needing_embeddings()
            .map_err(pending_error)?
    } else {
        Vec::new()
    };
    let stored_total = stored.len();
    let total = stored_total + assets.len();

    let mut stopped = false;
    let mut grouped_faces = 0;
    let mut grouped_photos = HashSet::new();
    let mut unreadable_photos = 0;

    if total > 0 {
        emit(FaceGroupEvent::Progress { done: 0, total });
    }

    for (index, (face, asset, embedding)) in stored.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            stopped = true;
            break;
        }
        if cat
            .group_face(face, &embedding, SFACE_SIMILARITY_THRESHOLD)
            .is_ok()
        {
            grouped_faces += 1;
            grouped_photos.insert(asset);
        }
        emit(FaceGroupEvent::Progress {
            done: index + 1,
            total,
        });
    }

    if let Some(load) = load
        && !stopped
        && !assets.is_empty()
    {
        let mut embed = load().map_err(|e| format!("no se pudo cargar el modelo SFace: {e}"))?;

        for (index, asset) in assets.into_iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                stopped = true;
                break;
            }

            let pending: Vec<_> = cat
                .asset_face_details(asset)
                .unwrap_or_default()
                .into_iter()
                .filter(|f| !f.has_embedding && catalog::is_groupable_face(f.score, f.bbox))
                .collect();

            if !pending.is_empty()
                && let Ok(Some(entry)) = cat.entry_for(asset)
            {
                match thumbs::decode(&entry.path, VISION_DECODE_MAX_PX) {
                    Ok(img) => {
                        let img = img.to_rgb8();
                        for face in pending {
                            let Ok(embedding) = embed(&img, &face.landmarks) else {
                                continue;
                            };
                            if cat
                                .group_face(face.id, &embedding, SFACE_SIMILARITY_THRESHOLD)
                                .is_ok()
                            {
                                grouped_faces += 1;
                            }
                        }
                        grouped_photos.insert(asset);
                    }
                    Err(_) => unreadable_photos += 1,
                }
            }

            emit(FaceGroupEvent::Progress {
                done: stored_total + index + 1,
                total,
            });
        }
    }

    Ok(FaceGroupEvent::Finished {
        stopped,
        total,
        grouped_faces,
        grouped_photos: grouped_photos.len(),
        unreadable_photos,
    })
}
