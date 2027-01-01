use crate::storage::db::FaceRecord;

/// Computes cosine similarity between two embedding vectors in `[-1.0, 1.0]`.
/// Returns `0.0` if lengths differ, either vector is empty, or norm is zero.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }

    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        return 0.0;
    }

    (dot / denom).clamp(-1.0, 1.0) as f32
}

/// Returns an L2-normalized copy of `v`.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return vec![0.0; v.len()];
    }
    v.iter().map(|&x| (x as f64 / norm) as f32).collect()
}

/// Serializes an `f32` embedding slice into little-endian bytes for SQLite BLOB storage.
pub fn embedding_to_bytes(embedding: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(embedding.len() * 4);
    for &v in embedding {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Deserializes little-endian bytes from a SQLite BLOB back into an `f32` embedding vector.
pub fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

/// Finds the highest-scoring enrolled face exceeding `threshold`.
pub fn best_face_match(
    query: &[f32],
    enrolled: &[FaceRecord],
    threshold: f32,
) -> Option<(i64, String, f32)> {
    let mut best: Option<(i64, String, f32)> = None;
    for face in enrolled {
        let sim = cosine_similarity(query, &face.embedding);
        if sim >= threshold && best.as_ref().map_or(true, |b| sim > b.2) {
            best = Some((face.id, face.name.clone(), sim));
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_properties() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![2.0, 4.0, 6.0];
        let c = vec![-1.0, -2.0, -3.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-5);
        assert!((cosine_similarity(&a, &c) + 1.0).abs() < 1e-5);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn test_embedding_blob_roundtrip() {
        let original = vec![0.25f32, -0.75, std::f32::consts::PI, 0.0];
        let bytes = embedding_to_bytes(&original);
        let decoded = bytes_to_embedding(&bytes);
        assert_eq!(original, decoded);
    }

    #[test]
    fn test_best_face_match() {
        let enrolled = vec![
            FaceRecord {
                id: 1,
                name: "Alice".to_string(),
                embedding: l2_normalize(&[1.0, 0.0, 0.0]),
                created_at: String::new(),
            },
            FaceRecord {
                id: 2,
                name: "Bob".to_string(),
                embedding: l2_normalize(&[0.0, 1.0, 0.0]),
                created_at: String::new(),
            },
        ];

        let query = l2_normalize(&[0.9, 0.2, 0.0]);
        let hit = best_face_match(&query, &enrolled, 0.7).unwrap();
        assert_eq!(hit.0, 1);
        assert_eq!(hit.1, "Alice");
        assert!(hit.2 > 0.9);
        assert!(best_face_match(&[0.0, 0.0, 1.0], &enrolled, 0.7).is_none());
    }
}
