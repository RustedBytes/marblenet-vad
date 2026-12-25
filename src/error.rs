use thiserror::Error;

/// Errors returned while loading a MarbleNet `.npz` archive or running inference.
#[derive(Debug, Error)]
pub enum VadError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("NPY deserialization error for '{name}': {source}")]
    Npy {
        name: String,
        #[source]
        source: ndarray_npy::ReadNpyError,
    },

    #[error("JSON config parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid NPY string array '{name}': {reason}")]
    InvalidNpyString { name: String, reason: String },

    #[error("Missing required array '{0}' in .npz archive")]
    MissingWeight(String),

    #[error("Shape mismatch for '{name}': expected {expected}, got {got:?}")]
    ShapeMismatch {
        name: String,
        expected: String,
        got: Vec<usize>,
    },

    #[error("Unsupported convolution configuration: stride={stride}, dilation={dilation}")]
    UnsupportedConv { stride: usize, dilation: usize },
}
