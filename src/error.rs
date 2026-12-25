use thiserror::Error;

/// Boxed underlying error. Kept opaque so that upgrading internal dependencies
/// (`zip`, `ndarray-npy`, `serde_json`) is not a breaking change for this crate.
pub(crate) type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Errors returned while loading a MarbleNet `.npz` archive or running inference.
///
/// Loading ([`MarbleNetVad::from_npz_file`](crate::MarbleNetVad::from_npz_file) and
/// friends) can return any variant. Inference only returns
/// [`ShapeMismatch`](Self::ShapeMismatch), when the input's feature count does not match
/// the model.
///
/// New variants may be added in minor releases, so match with a wildcard arm.
///
/// # Example
///
/// ```
/// use marblenet_vad::{MarbleNetVad, VadError};
///
/// match MarbleNetVad::from_npz_bytes(b"not a model") {
///     Ok(_) => unreachable!(),
///     Err(VadError::InvalidArchive { context, .. }) => eprintln!("bad file: {context}"),
///     Err(VadError::Io(e)) => eprintln!("I/O error: {e}"),
///     Err(other) => eprintln!("cannot load model: {other}"),
/// }
/// ```
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VadError {
    /// Reading the model file failed.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// The model archive is malformed: corrupt ZIP container, unreadable `.npy`
    /// entry, or a `config` entry that is not valid JSON. Use
    /// [`std::error::Error::source`] to get the underlying error, if any.
    #[error("invalid model archive: {context}")]
    #[non_exhaustive]
    InvalidArchive {
        /// What was being read when the error occurred.
        context: String,
        /// Underlying error, if any.
        #[source]
        source: Option<BoxError>,
    },

    /// A weight array required by the model configuration is not in the archive.
    #[error("missing required array '{0}' in .npz archive")]
    MissingWeight(String),

    /// A weight array or an input has a shape that does not match the model configuration.
    #[error("shape mismatch for '{name}': expected {expected}, got {got:?}")]
    #[non_exhaustive]
    ShapeMismatch {
        /// Array or input name.
        name: String,
        /// Expected shape, human readable.
        expected: String,
        /// Actual shape.
        got: Vec<usize>,
    },

    /// The architecture configuration stored in the archive is invalid or
    /// outside the limits this crate supports.
    #[error("invalid model config: {0}")]
    InvalidConfig(String),
}

impl VadError {
    pub(crate) fn archive(context: impl Into<String>, source: impl Into<BoxError>) -> Self {
        Self::InvalidArchive {
            context: context.into(),
            source: Some(source.into()),
        }
    }

    pub(crate) fn archive_msg(context: impl Into<String>) -> Self {
        Self::InvalidArchive {
            context: context.into(),
            source: None,
        }
    }

    pub(crate) fn shape(
        name: impl Into<String>,
        expected: impl Into<String>,
        got: &[usize],
    ) -> Self {
        Self::ShapeMismatch {
            name: name.into(),
            expected: expected.into(),
            got: got.to_vec(),
        }
    }
}
