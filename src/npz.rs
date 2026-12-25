//! Helpers for reading NumPy `.npz` archives containing both numeric (`f32`) arrays
//! and 0-D Unicode/byte string arrays (used for `config.npy`).

use std::io::{Read, Seek};

use ndarray::{Array1, Array2, Array3};
use ndarray_npy::ReadNpyExt;
use zip::ZipArchive;

use crate::error::VadError;

/// Reader wrapper over a NumPy `.npz` ZIP archive.
pub(crate) struct NpzArchive<R: Read + Seek> {
    archive: ZipArchive<R>,
}

impl<R: Read + Seek> NpzArchive<R> {
    pub(crate) fn new(reader: R) -> Result<Self, VadError> {
        Ok(Self {
            archive: ZipArchive::new(reader)?,
        })
    }

    fn open_entry(&mut self, name: &str) -> Result<zip::read::ZipFile<'_, R>, VadError> {
        let entry_name = if name.ends_with(".npy") {
            name.to_string()
        } else {
            format!("{name}.npy")
        };
        match self.archive.by_name(&entry_name) {
            Ok(file) => Ok(file),
            Err(zip::result::ZipError::FileNotFound) => Err(VadError::MissingWeight(entry_name)),
            Err(e) => Err(VadError::Zip(e)),
        }
    }

    pub(crate) fn read_array1(&mut self, name: &str) -> Result<Array1<f32>, VadError> {
        let mut entry = self.open_entry(name)?;
        Array1::<f32>::read_npy(&mut entry).map_err(|source| VadError::Npy {
            name: name.to_string(),
            source,
        })
    }

    pub(crate) fn read_array2(&mut self, name: &str) -> Result<Array2<f32>, VadError> {
        let mut entry = self.open_entry(name)?;
        Array2::<f32>::read_npy(&mut entry).map_err(|source| VadError::Npy {
            name: name.to_string(),
            source,
        })
    }

    pub(crate) fn read_array3(&mut self, name: &str) -> Result<Array3<f32>, VadError> {
        let mut entry = self.open_entry(name)?;
        Array3::<f32>::read_npy(&mut entry).map_err(|source| VadError::Npy {
            name: name.to_string(),
            source,
        })
    }

    /// Reads a 0-D NumPy string array (`<U...`, `>U...`, or `|S...`) such as `config.npy`.
    pub(crate) fn read_string(&mut self, name: &str) -> Result<String, VadError> {
        let mut entry = self.open_entry(name)?;
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        decode_npy_string(name, &bytes)
    }
}

/// Parses a single NumPy `.npy` file whose payload is a Unicode (`<U`/`>U`) or byte (`|S`) string.
pub(crate) fn decode_npy_string(name: &str, bytes: &[u8]) -> Result<String, VadError> {
    let err = |reason: String| VadError::InvalidNpyString {
        name: name.to_string(),
        reason,
    };

    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(err("invalid NPY magic header".into()));
    }

    let major = bytes[6];
    let (header_len, data_offset) = match major {
        1 => {
            let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (len, 10 + len)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(err("truncated NPY v2/v3 header".into()));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (len, 12 + len)
        }
        v => return Err(err(format!("unsupported NPY format version {v}"))),
    };

    if bytes.len() < data_offset {
        return Err(err("truncated NPY payload".into()));
    }

    let header_str = std::str::from_utf8(&bytes[data_offset - header_len..data_offset])
        .map_err(|e| err(format!("non-UTF8 NPY header: {e}")))?;

    let descr = extract_descr(header_str)
        .ok_or_else(|| err(format!("could not locate 'descr' in header: {header_str}")))?;
    let payload = &bytes[data_offset..];

    if let Some(count_str) = descr.strip_prefix("<U") {
        let count: usize = count_str
            .parse()
            .map_err(|_| err(format!("invalid descr '{descr}'")))?;
        decode_utf32(name, payload, count, true)
    } else if let Some(count_str) = descr.strip_prefix(">U") {
        let count: usize = count_str
            .parse()
            .map_err(|_| err(format!("invalid descr '{descr}'")))?;
        decode_utf32(name, payload, count, false)
    } else if let Some(count_str) = descr.strip_prefix("|S") {
        let count: usize = count_str
            .parse()
            .map_err(|_| err(format!("invalid descr '{descr}'")))?;
        let slice = payload.get(..count).unwrap_or(payload);
        let trimmed = slice
            .iter()
            .position(|&b| b == 0)
            .map_or(slice, |idx| &slice[..idx]);
        String::from_utf8(trimmed.to_vec()).map_err(|e| err(format!("invalid UTF-8 string: {e}")))
    } else {
        Err(err(format!("unsupported string dtype '{descr}'")))
    }
}

fn extract_descr(header: &str) -> Option<&str> {
    let key_idx = header.find("'descr'")?;
    let after_key = &header[key_idx + "'descr'".len()..];
    let colon_idx = after_key.find(':')?;
    let after_colon = after_key[colon_idx + 1..].trim_start();
    let quote = after_colon.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &after_colon[1..];
    let end = rest.find(quote)?;
    Some(&rest[..end])
}

fn decode_utf32(
    name: &str,
    payload: &[u8],
    count: usize,
    little_endian: bool,
) -> Result<String, VadError> {
    let expected_bytes = count * 4;
    if payload.len() < expected_bytes {
        return Err(VadError::InvalidNpyString {
            name: name.to_string(),
            reason: format!(
                "expected at least {expected_bytes} bytes for {count} UTF-32 chars, got {}",
                payload.len()
            ),
        });
    }
    let mut out = String::with_capacity(count);
    for chunk in payload[..expected_bytes].chunks_exact(4) {
        let code = if little_endian {
            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        } else {
            u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
        };
        if code == 0 {
            break;
        }
        let ch = char::from_u32(code).ok_or_else(|| VadError::InvalidNpyString {
            name: name.to_string(),
            reason: format!("invalid Unicode scalar value 0x{code:x}"),
        })?;
        out.push(ch);
    }
    Ok(out)
}
