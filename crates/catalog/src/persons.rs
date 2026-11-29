//! People and incremental face grouping.
//!
//! Faces detected by YuNet are incrementally assigned to persons using SFace's 128-dimensional
//! normalized embeddings and cosine similarity: a face joins a person when it is close to the
//! person's centroid (0.5) and also to most of its faces. Other faces create new unnamed persons.
//! User-assigned faces are permanent and never overridden by analysis.

use crate::{AssetId, Catalog, CatalogError};
use rusqlite::{OptionalExtension, params, params_from_iter};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub const SFACE_SIMILARITY_THRESHOLD: f32 = 0.5;

/// Measured on 804 faces of a real sample (docs/vision.md): below this score or size, or in
/// manga and illustrations, YuNet finds drawn or blurred faces that SFace cannot tell apart.
pub const GROUP_MIN_SCORE: f32 = 0.8;
pub const GROUP_MIN_SIDE_PX: f32 = 30.0;

/// Whether a detected face is clear enough to recognise a person from it.
pub fn is_groupable_face(score: f32, bbox: [f32; 4]) -> bool {
    score >= GROUP_MIN_SCORE && (bbox[2] - bbox[0]).min(bbox[3] - bbox[1]) >= GROUP_MIN_SIDE_PX
}

/// Smallest side, in pixels of the decode the embedding is computed from, of a face that is
/// grouped: a smaller one is mostly upscaling, and SFace then matches glasses and head shape.
/// UNCALIBRATED (docs/vision.md).
pub const FACE_MIN_SRC_SIDE_PX: f32 = 64.0;
/// Lowest «real human face» minus «something else» SigLIP 2 cosine of a face that is grouped.
/// Below zero so only clear animals, drawings or objects are left out. UNCALIBRATED.
pub const HUMAN_MIN_MARGIN: f32 = -0.02;

/// Least similar two persons can be for the user to be asked whether they are the same one.
/// UNCALIBRATED.
const SAME_PERSON_MIN_SIMILARITY: f32 = 0.45;
/// Largest persons tried as one side of that question, so its cost stays linear in persons.
const SAME_PERSON_ANCHORS: usize = 200;

/// Maximum number of highest-score face embeddings averaged to build a person's centroid.
const MAX_CENTROID_FACES: usize = 64;

/// The cosine OpenCV proposes for two SFace embeddings of the same person.
const MEMBER_SIMILARITY: f32 = 0.363;
/// Persons whose faces are compared, closest centroids first, so the cost per face stays
/// O(persons) plus at most this many times [`MAX_CENTROID_FACES`].
const MAX_CANDIDATES: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PersonId(pub i64);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Person {
    pub id: PersonId,
    pub name: Option<String>,
    pub hidden: bool,
    pub ignored: bool,
    /// Number of distinct images that contain this person.
    pub photo_count: usize,
    /// ID of a representative face for showing a thumbnail/crop.
    pub cover_face_id: Option<i64>,
    pub cover_asset_id: Option<AssetId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FaceDetail {
    pub id: i64,
    pub asset_id: AssetId,
    pub face_idx: usize,
    pub bbox: [f32; 4],
    pub score: f32,
    pub landmarks: [[f32; 2]; 5],
    pub person_id: Option<PersonId>,
    pub person_name: Option<String>,
    pub user_assigned: bool,
    pub similarity: Option<f32>,
    pub has_embedding: bool,
    /// Longest side of the original image, when known: faces are stored in the coordinates of
    /// the image decoded to at most 640 px.
    pub image_longest: Option<u32>,
}

/// Encodes a 128-dimensional f32 embedding into a 512-byte Little-Endian blob.
pub fn encode_face_embedding(emb: &[f32; 128]) -> [u8; 512] {
    let mut bytes = [0u8; 512];
    for (i, &val) in emb.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    bytes
}

/// Decodes a 512-byte Little-Endian blob into a 128-dimensional f32 embedding.
pub fn decode_face_embedding(blob: &[u8]) -> Option<[f32; 128]> {
    if blob.len() != 512 {
        return None;
    }
    let mut out = [0.0f32; 128];
    for (i, item) in out.iter_mut().enumerate() {
        let chunk = &blob[i * 4..i * 4 + 4];
        *item = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Some(out)
}

/// Cosine similarity between two L2-normalized 128-d vectors.
fn l2_normalize_128(v: &mut [f32; 128]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn cosine_similarity_128(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    // Eight independent sums, so the compiler can vectorize: a single running sum cannot be.
    let mut lanes = [0.0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>().clamp(-1.0, 1.0)
}

/// Whether `embedding` looks like the faces of `person_id` and not only like their average: of
/// the faces behind its centroid, at least three in four of the automatic ones, or of the
/// user-assigned ones, must reach [`MEMBER_SIMILARITY`]. With none to compare, the centroid
/// decides alone.
///
/// The centroid alone chains two similar people: once it sits between them, faces of both pass.
/// Three in four, not half, because in a group already 60/40 mixed the larger side would pass a
/// median by itself, while a few hard poses or old photos still do not shut a person out. The two
/// sets are judged apart so that faces added by hand because they look different (childhood
/// photos) do not stop the person from taking more like the ones the app grouped.
/// Provisional until checked on the sample the user approved (docs/vision.md).
fn resembles_members(
    conn: &rusqlite::Connection,
    person_id: i64,
    face_id: i64,
    embedding: &[f32; 128],
) -> Result<bool, CatalogError> {
    let mut stmt = conn.prepare_cached(
        "SELECT embedding, user_assigned = 1 FROM asset_face
         WHERE person_id = ?1 AND id <> ?2 AND embedding IS NOT NULL
         ORDER BY score DESC, id ASC
         LIMIT ?3",
    )?;
    let rows = stmt.query_map(
        params![person_id, face_id, MAX_CENTROID_FACES as i64],
        |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, bool>(1)?)),
    )?;
    // Indexed by `user_assigned`: automatic, then manual.
    let (mut members, mut alike) = ([0usize; 2], [0usize; 2]);
    for row in rows {
        let (blob, manual) = row?;
        if let Some(member) = decode_face_embedding(&blob) {
            members[usize::from(manual)] += 1;
            if cosine_similarity_128(embedding, &member) >= MEMBER_SIMILARITY {
                alike[usize::from(manual)] += 1;
            }
        }
    }
    Ok(members == [0, 0] || (0..2).any(|i| members[i] > 0 && alike[i] * 4 >= members[i] * 3))
}

/// Recomputes and stores the L2-normalized centroid for a single person using up to
/// [`MAX_CENTROID_FACES`] highest-score embeddings, keeping grouping O(persons) instead of O(faces).
fn recompute_person_centroid(
    conn: &rusqlite::Connection,
    person_id: i64,
) -> Result<(), CatalogError> {
    let mut stmt = conn.prepare_cached(
        "SELECT embedding FROM asset_face
         WHERE person_id = ?1 AND embedding IS NOT NULL
         ORDER BY score DESC, id ASC
         LIMIT ?2",
    )?;
    let mut centroid = [0.0f32; 128];
    let mut count = 0usize;
    let rows = stmt.query_map(params![person_id, MAX_CENTROID_FACES as i64], |r| {
        r.get::<_, Vec<u8>>(0)
    })?;
    for row in rows {
        if let Some(arr) = decode_face_embedding(&row?) {
            for (c, &v) in centroid.iter_mut().zip(&arr) {
                *c += v;
            }
            count += 1;
        }
    }
    drop(stmt);
    if count == 0 {
        conn.execute(
            "UPDATE person SET centroid = NULL WHERE id = ?1",
            [person_id],
        )?;
    } else {
        l2_normalize_128(&mut centroid);
        let blob = encode_face_embedding(&centroid);
        conn.execute(
            "UPDATE person SET centroid = ?1 WHERE id = ?2",
            params![blob.as_slice(), person_id],
        )?;
    }
    Ok(())
}

impl Catalog {
    /// Lists the persons with a face in a present photo under `roots`, ordered by photo count
    /// descending, then name/id. Counts and covers only use those photos.
    pub fn list_persons_in_roots(
        &self,
        include_hidden: bool,
        roots: &[PathBuf],
    ) -> Result<Vec<Person>, CatalogError> {
        let filter = if include_hidden { "1" } else { "p.hidden = 0" };
        self.persons_in_roots(roots, filter, 1, "photo_count DESC, p.name ASC, p.id ASC")
    }

    fn persons_in_roots(
        &self,
        roots: &[PathBuf],
        filter: &str,
        min_photos: usize,
        order: &str,
    ) -> Result<Vec<Person>, CatalogError> {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let seen = seen_faces(&root_marks(roots));
        let sql = format!(
            "{seen},
             counts AS (SELECT person_id, COUNT(DISTINCT asset_id) AS n,
                               max(CASE WHEN rank = 1 THEN id END) AS cover_id,
                               max(CASE WHEN rank = 1 THEN asset_id END) AS cover_asset
                        FROM seen GROUP BY person_id)
             SELECT p.id, p.name, p.hidden, p.ignored, c.n AS photo_count, c.cover_id, c.cover_asset
             FROM counts c CROSS JOIN person p ON p.id = c.person_id
             WHERE {filter} AND c.n >= {min_photos}
             ORDER BY {order}"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(root_keys(roots)), |r| {
            Ok(Person {
                id: PersonId(r.get(0)?),
                name: r.get(1)?,
                hidden: r.get::<_, i64>(2)? == 1,
                ignored: r.get::<_, i64>(3)? == 1,
                photo_count: r.get::<_, i64>(4)? as usize,
                cover_face_id: r.get(5)?,
                cover_asset_id: r.get::<_, Option<i64>>(6)?.map(AssetId),
            })
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Returns a single person by ID.
    pub fn get_person(&self, id: PersonId) -> Result<Option<Person>, CatalogError> {
        let row = self
            .conn
            .query_row(
                "SELECT p.id, p.name, p.hidden, p.ignored,
                        COUNT(DISTINCT af.asset_id) as photo_count,
                        (SELECT af2.id FROM asset_face af2 WHERE af2.person_id = p.id ORDER BY af2.score DESC LIMIT 1) as cover_face_id,
                        (SELECT af2.asset_id FROM asset_face af2 WHERE af2.person_id = p.id ORDER BY af2.score DESC LIMIT 1) as cover_asset_id
                 FROM person p
                 LEFT JOIN asset_face af ON af.person_id = p.id
                 WHERE p.id = ?1
                 GROUP BY p.id",
                [id.0],
                |r| {
                    Ok(Person {
                        id: PersonId(r.get(0)?),
                        name: r.get(1)?,
                        hidden: r.get::<_, i64>(2)? == 1,
                        ignored: r.get::<_, i64>(3)? == 1,
                        photo_count: r.get::<_, i64>(4)? as usize,
                        cover_face_id: r.get(5)?,
                        cover_asset_id: r.get::<_, Option<i64>>(6)?.map(AssetId),
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Finds an existing person with the exact name (case-insensitive).
    pub fn find_person_by_name(&self, name: &str) -> Result<Option<Person>, CatalogError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let row = self
            .conn
            .query_row(
                "SELECT p.id, p.name, p.hidden, p.ignored,
                        COUNT(DISTINCT af.asset_id) as photo_count,
                        (SELECT af2.id FROM asset_face af2 WHERE af2.person_id = p.id ORDER BY af2.score DESC LIMIT 1) as cover_face_id,
                        (SELECT af2.asset_id FROM asset_face af2 WHERE af2.person_id = p.id ORDER BY af2.score DESC LIMIT 1) as cover_asset_id
                 FROM person p
                 LEFT JOIN asset_face af ON af.person_id = p.id
                 WHERE lower(trim(p.name)) = lower(?1)
                 GROUP BY p.id",
                [trimmed],
                |r| {
                    Ok(Person {
                        id: PersonId(r.get(0)?),
                        name: r.get(1)?,
                        hidden: r.get::<_, i64>(2)? == 1,
                        ignored: r.get::<_, i64>(3)? == 1,
                        photo_count: r.get::<_, i64>(4)? as usize,
                        cover_face_id: r.get(5)?,
                        cover_asset_id: r.get::<_, Option<i64>>(6)?.map(AssetId),
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Creates a new person. Returns the new PersonId.
    pub fn create_person(&mut self, name: Option<&str>) -> Result<PersonId, CatalogError> {
        let trimmed = name.map(|s| s.trim()).filter(|s| !s.is_empty());
        self.conn.execute(
            "INSERT INTO person (name, hidden, ignored) VALUES (?1, 0, 0)",
            params![trimmed],
        )?;
        Ok(PersonId(self.conn.last_insert_rowid()))
    }

    /// Renames a person. If `new_name` is empty or None, clears the name.
    pub fn rename_person(
        &mut self,
        id: PersonId,
        new_name: Option<&str>,
    ) -> Result<(), CatalogError> {
        let trimmed = new_name.map(|s| s.trim()).filter(|s| !s.is_empty());
        self.conn.execute(
            "UPDATE person SET name = ?1 WHERE id = ?2",
            params![trimmed, id.0],
        )?;
        Ok(())
    }

    /// Marks a person as hidden (or unhidden).
    pub fn set_person_hidden(&mut self, id: PersonId, hidden: bool) -> Result<(), CatalogError> {
        self.conn.execute(
            "UPDATE person SET hidden = ?1 WHERE id = ?2",
            params![if hidden { 1 } else { 0 }, id.0],
        )?;
        Ok(())
    }

    /// Marks a person as ignored (or unignored).
    pub fn set_person_ignored(&mut self, id: PersonId, ignored: bool) -> Result<(), CatalogError> {
        self.conn.execute(
            "UPDATE person SET ignored = ?1 WHERE id = ?2",
            params![if ignored { 1 } else { 0 }, id.0],
        )?;
        Ok(())
    }

    /// Merges `source` person into `target` person.
    ///
    /// Reassigns all faces of `source` to `target` and marks the faces of both as user-assigned, so
    /// a regroup never splits what the user joined. If `target` was unnamed and `source` had a
    /// name, preserves `source`'s name on `target`. Then deletes `source`.
    pub fn merge_persons(
        &mut self,
        source: PersonId,
        target: PersonId,
    ) -> Result<(), CatalogError> {
        if source == target {
            return Ok(());
        }
        // Immediate: a deferred read-then-write fails at once if another connection is writing.
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let source_name: Option<String> = tx
            .query_row("SELECT name FROM person WHERE id = ?1", [source.0], |r| {
                r.get::<_, Option<String>>(0)
            })
            .optional()?
            .flatten();
        let target_name: Option<String> = tx
            .query_row("SELECT name FROM person WHERE id = ?1", [target.0], |r| {
                r.get::<_, Option<String>>(0)
            })
            .optional()?
            .flatten();

        if target_name.as_deref().unwrap_or("").trim().is_empty()
            && let Some(sname) = source_name
            && !sname.trim().is_empty()
        {
            tx.execute(
                "UPDATE person SET name = ?1 WHERE id = ?2",
                params![sname.trim(), target.0],
            )?;
        }

        tx.execute(
            "UPDATE asset_face SET person_id = ?1, user_assigned = 1 WHERE person_id IN (?1, ?2)",
            params![target.0, source.0],
        )?;
        // Who was not `source` is not `target` either. Deleting `source` drops its own rows.
        tx.execute(
            "INSERT OR IGNORE INTO person_not_same (a, b)
             SELECT min(?1, other), max(?1, other)
             FROM (SELECT iif(a = ?2, b, a) AS other FROM person_not_same WHERE ?2 IN (a, b))
             WHERE other <> ?1",
            params![target.0, source.0],
        )?;
        tx.execute("DELETE FROM person WHERE id = ?1", [source.0])?;
        recompute_person_centroid(&tx, target.0)?;
        tx.commit()?;
        Ok(())
    }

    /// Removes an asset from a person: clears `person_id` on all faces of that asset that belong to
    /// `person`, and marks them `user_assigned = 1` so future grouping does not re-add them.
    pub fn remove_asset_from_person(
        &mut self,
        asset: AssetId,
        person: PersonId,
    ) -> Result<(), CatalogError> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE asset_face SET person_id = NULL, user_assigned = 1, similarity = NULL
             WHERE asset_id = ?1 AND person_id = ?2",
            params![asset.0, person.0],
        )?;
        recompute_person_centroid(&tx, person.0)?;
        tx.commit()?;
        Ok(())
    }

    /// Assigns a specific face to a person. If `user_assigned` is true, future analysis will not
    /// reassign it.
    pub fn assign_face_to_person(
        &mut self,
        face_id: i64,
        person: PersonId,
        user_assigned: bool,
    ) -> Result<(), CatalogError> {
        // Immediate: a deferred read-then-write fails at once if another connection is writing.
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let prev_pid: Option<i64> = tx
            .query_row(
                "SELECT person_id FROM asset_face WHERE id = ?1",
                [face_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        tx.execute(
            "UPDATE asset_face SET person_id = ?1, user_assigned = ?2 WHERE id = ?3",
            params![person.0, if user_assigned { 1 } else { 0 }, face_id],
        )?;
        if let Some(old_pid) = prev_pid
            && old_pid != person.0
        {
            recompute_person_centroid(&tx, old_pid)?;
        }
        recompute_person_centroid(&tx, person.0)?;
        tx.commit()?;
        Ok(())
    }

    /// Returns unnamed, non-ignored, non-hidden persons that appear in `>= min_photos` distinct
    /// present photos under `roots`.
    pub fn unnamed_persons_with_min_photos_in_roots(
        &self,
        min_photos: usize,
        roots: &[PathBuf],
    ) -> Result<Vec<Person>, CatalogError> {
        self.persons_in_roots(
            roots,
            "(p.name IS NULL OR trim(p.name) = '') AND p.ignored = 0 AND p.hidden = 0",
            min_photos,
            "photo_count DESC, p.id ASC",
        )
    }

    /// A pair of `persons` (largest first, as [`Catalog::list_persons_in_roots`] returns them) to
    /// ask the user whether they are the same one: the visible pair with the most similar
    /// centroids among those with a side in the [`SAME_PERSON_ANCHORS`] largest. Centroids above
    /// the grouping threshold count too: a person's centroid can drift towards one created
    /// earlier, and nothing merges two persons. Leaves out pairs answered "no", `postponed` pairs
    /// (ordered as [`person_pair`]) and two different names, which the user already told apart.
    /// The first of the pair is the one to keep.
    pub fn same_person_candidate(
        &self,
        persons: &[Person],
        postponed: &HashSet<(PersonId, PersonId)>,
    ) -> Result<Option<(Person, Person)>, CatalogError> {
        let mut centroids = HashMap::new();
        let mut stmt = self
            .conn
            .prepare("SELECT id, centroid FROM person WHERE centroid IS NOT NULL")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            if let Some(centroid) = decode_face_embedding(&row.get::<_, Vec<u8>>(1)?) {
                centroids.insert(PersonId(row.get(0)?), centroid);
            }
        }
        let mut stmt = self.conn.prepare("SELECT a, b FROM person_not_same")?;
        let denied: HashSet<(PersonId, PersonId)> = stmt
            .query_map([], |r| Ok((PersonId(r.get(0)?), PersonId(r.get(1)?))))?
            .collect::<Result<_, _>>()?;
        let persons: Vec<(&Person, [f32; 128])> = persons
            .iter()
            .filter(|p| !p.hidden && !p.ignored)
            .filter_map(|p| Some((p, *centroids.get(&p.id)?)))
            .collect();

        let mut best: Option<(&Person, &Person, f32)> = None;
        for (i, (anchor, centre)) in persons.iter().take(SAME_PERSON_ANCHORS).enumerate() {
            for (other, centroid) in &persons[i + 1..] {
                let sim = cosine_similarity_128(centre, centroid);
                // The cheap tests first: almost no pair gets to the lookups.
                if sim < SAME_PERSON_MIN_SIMILARITY || best.is_some_and(|(_, _, s)| sim <= s) {
                    continue;
                }
                let pair = person_pair(anchor.id, other.id);
                if !denied.contains(&pair)
                    && !postponed.contains(&pair)
                    && (anchor.name.is_none() || other.name.is_none() || anchor.name == other.name)
                {
                    best = Some((anchor, other, sim));
                }
            }
        }
        Ok(best.map(|(anchor, other, _)| {
            let (anchor, other) = (anchor.clone(), other.clone());
            if anchor.name.is_none() && other.name.is_some() {
                (other, anchor)
            } else {
                (anchor, other)
            }
        }))
    }

    /// Remembers that the user said `x` and `y` are different people.
    pub fn mark_persons_not_same(&mut self, x: PersonId, y: PersonId) -> Result<(), CatalogError> {
        let (a, b) = person_pair(x, y);
        self.conn.execute(
            "INSERT OR IGNORE INTO person_not_same (a, b) VALUES (?1, ?2)",
            params![a.0, b.0],
        )?;
        Ok(())
    }

    /// Returns face details for all faces in `asset`, with person name and user_assigned status.
    pub fn asset_face_details(&self, asset: AssetId) -> Result<Vec<FaceDetail>, CatalogError> {
        let mut stmt = self.conn.prepare(
            "SELECT af.id, af.asset_id, af.face_idx, af.x1, af.y1, af.x2, af.y2, af.score,
                    af.landmarks, af.person_id, p.name, af.user_assigned, af.similarity,
                    af.embedding IS NOT NULL, max(a.width, a.height)
             FROM asset_face af
             JOIN asset a ON a.id = af.asset_id
             LEFT JOIN person p ON p.id = af.person_id
             WHERE af.asset_id = ?1
             ORDER BY af.face_idx ASC",
        )?;
        let rows = stmt.query_map([asset.0], face_detail_from_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Returns named persons detected or assigned in the asset, deduplicated and sorted.
    pub fn named_persons_of(&self, asset: AssetId) -> Result<Vec<String>, CatalogError> {
        let details = self.asset_face_details(asset)?;
        let mut set = std::collections::BTreeSet::new();
        for d in details {
            if let Some(name) = d.person_name {
                let trimmed = name.trim();
                if !trimmed.is_empty() {
                    set.insert(trimmed.to_string());
                }
            }
        }
        Ok(set.into_iter().collect())
    }

    /// Returns face details for the faces of `person` in present photos under `roots`.
    pub fn person_faces_in_roots(
        &self,
        person: PersonId,
        roots: &[PathBuf],
    ) -> Result<Vec<FaceDetail>, CatalogError> {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let seen = face_in_roots("af", &root_marks(roots));
        let sql = format!(
            "SELECT af.id, af.asset_id, af.face_idx, af.x1, af.y1, af.x2, af.y2, af.score,
                    af.landmarks, af.person_id, p.name, af.user_assigned, af.similarity,
                    af.embedding IS NOT NULL, max(a.width, a.height)
             FROM asset_face af
             JOIN asset a ON a.id = af.asset_id
             JOIN person p ON p.id = af.person_id
             WHERE af.person_id = {} AND {seen}
             ORDER BY af.score DESC, af.id ASC",
            person.0
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(root_keys(roots)), face_detail_from_row)?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The cover face of every person visible under `roots`, picked as `list_persons_in_roots`
    /// picks it, with the path of a present copy of its photo under `roots` and the photo's
    /// SHA-256. One query for all persons.
    pub fn person_covers_in_roots(
        &self,
        roots: &[PathBuf],
    ) -> Result<Vec<(FaceDetail, Option<PathBuf>, String)>, CatalogError> {
        if roots.is_empty() {
            return Ok(Vec::new());
        }
        let marks = root_marks(roots);
        let seen = seen_faces(&marks);
        let sql = format!(
            "{seen}
             SELECT af.id, af.asset_id, af.face_idx, af.x1, af.y1, af.x2, af.y2, af.score,
                    af.landmarks, af.person_id, p.name, af.user_assigned, af.similarity,
                    af.embedding IS NOT NULL, max(a.width, a.height),
                    (SELECT l.path FROM location l
                     WHERE l.asset_id = af.asset_id AND l.missing = 0 AND l.root IN ({marks})
                     ORDER BY l.path ASC LIMIT 1),
                    a.sha256
             FROM seen s
             CROSS JOIN asset_face af ON af.id = s.id
             JOIN person p ON p.id = af.person_id
             JOIN asset a ON a.id = af.asset_id
             WHERE s.rank = 1"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(root_keys(roots)), |r| {
            Ok((
                face_detail_from_row(r)?,
                r.get::<_, Option<String>>(15)?.map(PathBuf::from),
                r.get(16)?,
            ))
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// Incrementally groups `face_id` using its 128-dimensional L2-normalized embedding.
    ///
    /// - If `face_id` is user-assigned (`user_assigned == 1`), its person assignment (including an
    ///   explicit removal where `person_id` is `None`) is never changed.
    /// - Otherwise, compares against all existing persons' stored centroids (O(persons), not O(faces)).
    /// - Takes the closest centroids with similarity >= `threshold`, at most [`MAX_CANDIDATES`], and
    ///   assigns the face to the first person whose faces it resembles too (`resembles_members`).
    /// - If none does: creates a new unnamed person with this embedding as its centroid and
    ///   assigns the face.
    ///
    /// Saves the embedding on `asset_face`. Returns the assigned `PersonId` (or `None` if the face
    /// was explicitly removed by the user).
    pub fn group_face(
        &mut self,
        face_id: i64,
        embedding: &[f32; 128],
        threshold: f32,
    ) -> Result<Option<PersonId>, CatalogError> {
        let blob = encode_face_embedding(embedding);
        // Immediate: a deferred read-then-write fails at once if another connection is writing.
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        // 1. Check if user assigned (either pinned to a person or explicitly removed)
        let current: Option<(Option<i64>, i64)> = tx
            .query_row(
                "SELECT person_id, user_assigned FROM asset_face WHERE id = ?1",
                [face_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;

        let Some((existing_pid, user_assigned)) = current else {
            return Err(CatalogError::InvalidOperation(format!(
                "no se encontró el rostro {face_id}"
            )));
        };

        if user_assigned == 1 {
            tx.execute(
                "UPDATE asset_face SET embedding = ?1 WHERE id = ?2",
                params![blob.as_slice(), face_id],
            )?;
            if let Some(pid) = existing_pid {
                recompute_person_centroid(&tx, pid)?;
            }
            tx.commit()?;
            return Ok(existing_pid.map(PersonId));
        }

        // 2. Compare against stored person centroids (O(persons))
        let mut candidates: Vec<(i64, f32)> = Vec::new();
        {
            let mut stmt =
                tx.prepare_cached("SELECT id, centroid FROM person WHERE centroid IS NOT NULL")?;
            let rows = stmt.query_map([], |r| {
                let pid: i64 = r.get(0)?;
                let b: Vec<u8> = r.get(1)?;
                Ok((pid, b))
            })?;
            for row in rows {
                let (pid, bytes) = row?;
                if let Some(centroid) = decode_face_embedding(&bytes) {
                    let sim = cosine_similarity_128(embedding, &centroid);
                    if sim >= threshold {
                        candidates.push((pid, sim));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut best_person: Option<(i64, f32)> = None;
        for (pid, sim) in candidates.into_iter().take(MAX_CANDIDATES) {
            if resembles_members(&tx, pid, face_id, embedding)? {
                best_person = Some((pid, sim));
                break;
            }
        }

        // 3. Assign to best person or create a new unnamed person
        let (assigned_pid, sim_val, created_new) = match best_person {
            Some((pid, sim)) => (pid, sim, false),
            None => {
                tx.execute(
                    "INSERT INTO person (name, hidden, ignored, centroid) VALUES (NULL, 0, 0, ?1)",
                    [blob.as_slice()],
                )?;
                let new_pid = tx.last_insert_rowid();
                (new_pid, 1.0f32, true)
            }
        };

        tx.execute(
            "UPDATE asset_face
             SET person_id = ?1, similarity = ?2, user_assigned = 0, embedding = ?3
             WHERE id = ?4",
            params![assigned_pid, f64::from(sim_val), blob.as_slice(), face_id],
        )?;

        if !created_new {
            recompute_person_centroid(&tx, assigned_pid)?;
        }
        if let Some(old_pid) = existing_pid
            && old_pid != assigned_pid
        {
            recompute_person_centroid(&tx, old_pid)?;
        }

        tx.commit()?;
        Ok(Some(PersonId(assigned_pid)))
    }

    /// Clears all computed face grouping data: deletes all persons and clears person_id,
    /// similarity, user_assigned, and embedding on all asset_face rows.
    ///
    /// Does NOT delete face bounding boxes or touch any labels/tags or other catalog data.
    pub fn clear_face_grouping_data(&mut self) -> Result<(), CatalogError> {
        let tx = self.conn.transaction()?;
        tx.execute("DELETE FROM person", [])?;
        tx.execute(
            "UPDATE asset_face
             SET person_id = NULL, user_assigned = 0, similarity = NULL, embedding = NULL,
                 src_side = NULL, human_margin = NULL, embed_version = 1",
            [],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Undoes the automatic assignments of the persons the user has not touched, so grouping can
    /// run again with the stored embeddings, and deletes those left without faces.
    ///
    /// A touched person (not in [`UNTOUCHED_PERSON_SQL`]) keeps all its faces. Faces not
    /// groupable by score or size, in drawn images or without embedding stay put. The others
    /// leave, also those that now fail [`QUALITY_FACE_SQL`] and so stay ungrouped: that is how a
    /// retuned limit reaches the existing groups.
    pub fn reset_automatic_face_grouping(&mut self) -> Result<(), CatalogError> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        tx.execute(
            &format!(
                "UPDATE asset_face SET person_id = NULL, similarity = NULL
                 WHERE user_assigned = 0 AND embedding IS NOT NULL AND {GROUPABLE_FACE_SQL}
                   AND person_id IN ({UNTOUCHED_PERSON_SQL})"
            ),
            params![GROUP_MIN_SCORE, GROUP_MIN_SIDE_PX],
        )?;
        tidy_untouched_persons(&tx)?;
        tx.commit()?;
        Ok(())
    }

    /// Before redoing outdated embeddings: undoes the automatic assignments made from them in
    /// persons the user has not touched, and drops those embeddings, so a run stopped midway
    /// never groups an old one next to new ones. Their faces stay pending for
    /// [`Catalog::assets_with_faces_needing_embeddings`]. Touched persons and the faces the user
    /// decided on keep everything until their embedding is replaced. Returns whether some face
    /// left its group, in which case persons may have been deleted and their ids reused.
    pub fn reset_outdated_face_grouping(&mut self) -> Result<bool, CatalogError> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let changed = tx.execute(
            &format!(
                "UPDATE asset_face SET person_id = NULL, similarity = NULL, embedding = NULL
                 WHERE {OUTDATED_FACE_SQL} AND user_assigned = 0
                   AND (person_id IS NULL OR person_id IN ({UNTOUCHED_PERSON_SQL}))"
            ),
            [],
        )?;
        if changed > 0 {
            tidy_untouched_persons(&tx)?;
        }
        tx.commit()?;
        Ok(changed > 0)
    }

    /// Whether some stored embedding is older than the current version.
    pub fn has_outdated_face_embeddings(&self) -> Result<bool, CatalogError> {
        Ok(self.conn.query_row(
            &format!("SELECT EXISTS (SELECT 1 FROM asset_face WHERE {OUTDATED_FACE_SQL})"),
            [],
            |r| r.get(0),
        )?)
    }

    /// Stores a new embedding of `face_id` with what it was read from, leaving its person as it
    /// is. `src_side` is the face's smaller side in the decode used; `human_margin` is `None`
    /// when it was not checked. Returns whether the face now waits to be grouped.
    pub fn store_face_embedding(
        &mut self,
        face_id: i64,
        embedding: &[f32; 128],
        src_side: f32,
        human_margin: Option<f32>,
    ) -> Result<bool, CatalogError> {
        let tx = self
            .conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        // 2 is the current version: see `OUTDATED_FACE_SQL`.
        tx.execute(
            "UPDATE asset_face
             SET embedding = ?1, src_side = ?2, human_margin = ?3, embed_version = 2
             WHERE id = ?4",
            params![
                encode_face_embedding(embedding).as_slice(),
                src_side,
                human_margin,
                face_id
            ],
        )?;
        let person: Option<i64> = tx
            .query_row(
                "SELECT person_id FROM asset_face WHERE id = ?1",
                [face_id],
                |r| r.get(0),
            )
            .optional()?
            .flatten();
        if let Some(person) = person {
            recompute_person_centroid(&tx, person)?;
        }
        let waiting = tx.query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM asset_face
                                WHERE id = ?5 AND {UNGROUPED_FACE_SQL} AND {GROUPABLE_FACE_SQL}
                                  AND {QUALITY_FACE_SQL})"
            ),
            params![
                GROUP_MIN_SCORE,
                GROUP_MIN_SIDE_PX,
                FACE_MIN_SRC_SIDE_PX,
                HUMAN_MIN_MARGIN,
                face_id
            ],
            |r| r.get(0),
        )?;
        tx.commit()?;
        Ok(waiting)
    }

    /// Faces with an embedding and no person that the user did not decide on: what
    /// [`Catalog::reset_automatic_face_grouping`] leaves to group again. Best faces first, so
    /// they start the groups.
    pub fn ungrouped_face_embeddings(
        &self,
    ) -> Result<Vec<(i64, AssetId, [f32; 128])>, CatalogError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT id, asset_id, embedding
             FROM asset_face
             WHERE {UNGROUPED_FACE_SQL} AND {GROUPABLE_FACE_SQL} AND {QUALITY_FACE_SQL}
             ORDER BY score DESC, id ASC"
        ))?;
        let limits = params![
            GROUP_MIN_SCORE,
            GROUP_MIN_SIDE_PX,
            FACE_MIN_SRC_SIDE_PX,
            HUMAN_MIN_MARGIN
        ];
        let rows = stmt.query_map(limits, |r| {
            Ok((r.get(0)?, AssetId(r.get(1)?), r.get::<_, Vec<u8>>(2)?))
        })?;
        let mut faces = Vec::new();
        for row in rows {
            let (id, asset, blob) = row?;
            if let Some(embedding) = decode_face_embedding(&blob) {
                faces.push((id, asset, embedding));
            }
        }
        Ok(faces)
    }

    /// Whether [`Catalog::ungrouped_face_embeddings`] has anything to return, without reading the
    /// embeddings.
    pub fn has_ungrouped_face_embeddings(&self) -> Result<bool, CatalogError> {
        Ok(self.conn.query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM asset_face
                                WHERE {UNGROUPED_FACE_SQL} AND {GROUPABLE_FACE_SQL}
                                  AND {QUALITY_FACE_SQL})"
            ),
            params![
                GROUP_MIN_SCORE,
                GROUP_MIN_SIDE_PX,
                FACE_MIN_SRC_SIDE_PX,
                HUMAN_MIN_MARGIN
            ],
            |r| r.get(0),
        )?)
    }

    /// Assets with a face whose embedding is missing or outdated. First those where such a face
    /// keeps its person, so those centroids are current before other faces are grouped.
    pub fn assets_with_faces_needing_embeddings(&self) -> Result<Vec<AssetId>, CatalogError> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT asset_id
             FROM asset_face
             WHERE {}
             GROUP BY asset_id
             ORDER BY max(embedding IS NOT NULL AND person_id IS NOT NULL) DESC, asset_id ASC",
            needs_embedding_sql()
        ))?;
        let rows = stmt.query_map(params![GROUP_MIN_SCORE, GROUP_MIN_SIDE_PX], |r| {
            Ok(AssetId(r.get(0)?))
        })?;
        Ok(rows.collect::<Result<_, _>>()?)
    }

    /// The faces of `asset` that put it in [`Catalog::assets_with_faces_needing_embeddings`].
    pub fn faces_needing_embeddings(
        &self,
        asset: AssetId,
    ) -> Result<Vec<FaceDetail>, CatalogError> {
        let mut stmt = self.conn.prepare_cached(&format!(
            "SELECT id FROM asset_face WHERE asset_id = ?3 AND ({})",
            needs_embedding_sql()
        ))?;
        let ids: HashSet<i64> = stmt
            .query_map(params![GROUP_MIN_SCORE, GROUP_MIN_SIDE_PX, asset.0], |r| {
                r.get(0)
            })?
            .collect::<Result<_, _>>()?;
        let mut faces = self.asset_face_details(asset)?;
        faces.retain(|f| ids.contains(&f.id));
        Ok(faces)
    }
}

/// Deletes the untouched persons left without faces and refreshes the centroids of the others.
fn tidy_untouched_persons(conn: &rusqlite::Connection) -> Result<(), CatalogError> {
    conn.execute(
        &format!(
            "DELETE FROM person
             WHERE id IN ({UNTOUCHED_PERSON_SQL})
               AND id NOT IN (SELECT person_id FROM asset_face WHERE person_id IS NOT NULL)"
        ),
        [],
    )?;
    let left: Vec<i64> = conn
        .prepare(UNTOUCHED_PERSON_SQL)?
        .query_map([], |r| r.get(0))?
        .collect::<Result<_, _>>()?;
    for person in left {
        recompute_person_centroid(conn, person)?;
    }
    Ok(())
}

/// The rows of `asset_face` to read from their photo. Binds as [`GROUPABLE_FACE_SQL`].
fn needs_embedding_sql() -> String {
    format!("({OUTDATED_FACE_SQL}) OR (embedding IS NULL AND {GROUPABLE_FACE_SQL})")
}

/// Two persons in the order `person_not_same` stores them.
pub fn person_pair(x: PersonId, y: PersonId) -> (PersonId, PersonId) {
    (x.min(y), x.max(y))
}

/// The rows of `asset_face` with a stored embedding still to group.
const UNGROUPED_FACE_SQL: &str =
    "person_id IS NULL AND user_assigned = 0 AND embedding IS NOT NULL";

/// The rows of `asset_face` with an outdated embedding. Version 2, the current one, reads the
/// face from a large decode and records `src_side` and `human_margin`.
const OUTDATED_FACE_SQL: &str = "embedding IS NOT NULL AND embed_version < 2";

/// What reading the face from its photo found, where known: a face large enough and apparently
/// human. Bind [`FACE_MIN_SRC_SIDE_PX`] to `?3` and [`HUMAN_MIN_MARGIN`] to `?4`.
const QUALITY_FACE_SQL: &str = "(src_side IS NULL OR src_side >= ?3)
    AND (human_margin IS NULL OR human_margin >= ?4)";

/// The rows of `asset_face` that grouping looks at: [`is_groupable_face`] outside drawn images.
/// Bind [`GROUP_MIN_SCORE`] to `?1` and [`GROUP_MIN_SIDE_PX`] to `?2`.
const GROUPABLE_FACE_SQL: &str = "score >= ?1 AND min(x2 - x1, y2 - y1) >= ?2
    AND asset_id NOT IN (SELECT al.asset_id FROM asset_label al JOIN label l ON l.id = al.label_id
                         WHERE l.kind = 'category' AND l.name IN ('Manga', 'Ilustración')
                           AND al.status <> 'rejected')";

/// Ids of the persons the user never decided anything about: no name, not hidden or ignored, no
/// user-assigned face and no answer to «¿Son la misma persona?».
const UNTOUCHED_PERSON_SQL: &str = "SELECT id FROM person p
    WHERE trim(coalesce(name, '')) = '' AND hidden = 0 AND ignored = 0
      AND NOT EXISTS (SELECT 1 FROM asset_face u WHERE u.person_id = p.id AND u.user_assigned = 1)
      AND NOT EXISTS (SELECT 1 FROM person_not_same n WHERE p.id IN (n.a, n.b))";

/// Numbered placeholders for `roots`, so one query can repeat them and bind each root once.
fn root_marks(roots: &[PathBuf]) -> String {
    let marks: Vec<String> = (1..=roots.len()).map(|i| format!("?{i}")).collect();
    marks.join(",")
}

fn root_keys(roots: &[PathBuf]) -> impl Iterator<Item = String> + '_ {
    roots.iter().map(|r| r.to_string_lossy().into_owned())
}

/// SQL condition: the photo of face `face` has a present copy under the roots bound to `marks`.
fn face_in_roots(face: &str, marks: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM location l WHERE l.asset_id = {face}.asset_id \
                 AND l.missing = 0 AND l.root IN ({marks}))"
    )
}

/// `WITH seen AS (...)`: every grouped face whose photo is present under the roots bound to
/// `marks`, ranked per person by score (then id), so the cover is `rank = 1`. Evaluated once:
/// a correlated subquery per person made the persons list three times slower.
fn seen_faces(marks: &str) -> String {
    format!(
        "WITH seen AS MATERIALIZED (
             SELECT af.id, af.asset_id, af.person_id,
                    ROW_NUMBER() OVER (PARTITION BY af.person_id
                                       ORDER BY af.score DESC, af.id ASC) AS rank
             FROM asset_face af
             WHERE af.person_id IS NOT NULL
               AND af.asset_id IN (SELECT asset_id FROM location
                                   WHERE missing = 0 AND root IN ({marks})))"
    )
}

/// Reads the first 15 columns that `asset_face_details` and `person_faces_in_roots` select.
fn face_detail_from_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<FaceDetail> {
    let lm_str: Option<String> = r.get(8)?;
    let landmarks = lm_str
        .as_deref()
        .and_then(crate::vision::decode_landmarks)
        .unwrap_or([[0.0, 0.0]; 5]);
    let person_id: Option<i64> = r.get(9)?;
    Ok(FaceDetail {
        id: r.get(0)?,
        asset_id: AssetId(r.get(1)?),
        face_idx: r.get::<_, i64>(2)? as usize,
        bbox: [
            r.get::<_, f64>(3)? as f32,
            r.get::<_, f64>(4)? as f32,
            r.get::<_, f64>(5)? as f32,
            r.get::<_, f64>(6)? as f32,
        ],
        score: r.get::<_, f64>(7)? as f32,
        landmarks,
        person_id: person_id.map(PersonId),
        person_name: r.get(10)?,
        user_assigned: r.get::<_, i64>(11)? == 1,
        similarity: r.get::<_, Option<f64>>(12)?.map(|s| s as f32),
        has_embedding: r.get::<_, i64>(13)? == 1,
        image_longest: r.get::<_, Option<i64>>(14)?.map(|v| v as u32),
    })
}
