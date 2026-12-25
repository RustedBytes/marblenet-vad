//! Helpers for reading NumPy `.npz` archives containing both numeric (`f32`) arrays
//! and 0-D Unicode/byte string arrays (used for `config.npy`).
//!
//! Model files are treated as untrusted input: every entry is read with a size cap,
//! and the shape declared in an `.npy` header is checked against the number of payload
//! bytes actually present before any array is allocated.
//!
//! Only the small subset of the `.npy` format that MarbleNet exports use is supported:
//! format versions 1–3, `float32` arrays (`<f4` or `>f4`, C or Fortran order) and 0-D
//! string arrays. Arrays are always returned in standard (C-contiguous) layout.

use std::io::{Read, Seek};

use ndarray::{Array, Array1, Array2, Array3, Dimension, IxDyn, ShapeBuilder};
use zip::ZipArchive;

use crate::error::VadError;

/// Maximum decompressed size of a single `.npy` entry. The reference model's
/// largest entry is ~41 KiB; this leaves ample room for larger compatible exports
/// while bounding memory used by a malicious or corrupt archive (ZIP bombs).
const MAX_ENTRY_BYTES: u64 = 64 * 1024 * 1024;

/// Upper bound on the length of a string entry (characters). The `config`
/// entry of a MarbleNet export is well under 1 KiB; this rejects crafted
/// headers before any arithmetic or allocation depends on the count.
const MAX_STRING_CHARS: usize = 1 << 20;

/// Reader wrapper over a NumPy `.npz` ZIP archive.
pub(crate) struct NpzArchive<R: Read + Seek> {
    archive: ZipArchive<R>,
}

impl<R: Read + Seek> NpzArchive<R> {
    pub(crate) fn new(reader: R) -> Result<Self, VadError> {
        let archive = ZipArchive::new(reader)
            .map_err(|e| VadError::archive("cannot open ZIP container", e))?;
        Ok(Self { archive })
    }

    /// Reads a whole `.npy` entry into memory, refusing entries above [`MAX_ENTRY_BYTES`].
    fn read_entry(&mut self, name: &str) -> Result<Vec<u8>, VadError> {
        // Callers pass array names without the extension, as NumPy's `np.load` does.
        let entry_name = format!("{name}.npy");
        let entry = match self.archive.by_name(&entry_name) {
            Ok(file) => file,
            Err(zip::result::ZipError::FileNotFound) => {
                return Err(VadError::MissingWeight(entry_name))
            }
            Err(e) => {
                return Err(VadError::archive(
                    format!("cannot open entry '{entry_name}'"),
                    e,
                ))
            }
        };
        // Do not trust the size in the ZIP directory; cap what is actually decompressed.
        let mut bytes = Vec::new();
        entry
            .take(MAX_ENTRY_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| VadError::archive(format!("cannot read entry '{entry_name}'"), e))?;
        if bytes.len() as u64 > MAX_ENTRY_BYTES {
            return Err(VadError::archive_msg(format!(
                "entry '{entry_name}' exceeds the {MAX_ENTRY_BYTES}-byte limit"
            )));
        }
        Ok(bytes)
    }

    /// Reads a numeric entry after checking its declared shape against its real size.
    /// Reads a `float32` entry of rank `D` into a C-contiguous array.
    fn read_f32_array<D: Dimension>(&mut self, name: &str) -> Result<Array<f32, D>, VadError> {
        let bytes = self.read_entry(name)?;
        let (header, payload) = parse_f32_npy(name, &bytes)?;
        let err = |reason: String| VadError::archive_msg(format!("array '{name}': {reason}"));

        if let Some(ndim) = D::NDIM {
            if header.shape.len() != ndim {
                return Err(err(format!(
                    "expected a {ndim}-D array, got shape {:?}",
                    header.shape
                )));
            }
        }

        // `parse_f32_npy` guarantees `payload.len() == 4 * product(shape)`.
        let data: Vec<f32> = (0..payload.len() / 4)
            .map(|i| {
                let b = [
                    payload[4 * i],
                    payload[4 * i + 1],
                    payload[4 * i + 2],
                    payload[4 * i + 3],
                ];
                if header.big_endian {
                    f32::from_be_bytes(b)
                } else {
                    f32::from_le_bytes(b)
                }
            })
            .collect();

        let array = Array::from_shape_vec(IxDyn(&header.shape).set_f(header.fortran_order), data)
            .map_err(|e| err(format!("cannot build array: {e}")))?
            .into_dimensionality::<D>()
            .map_err(|e| err(format!("cannot build array: {e}")))?;

        // The convolution kernels index raw slices, so always hand out C-contiguous data.
        Ok(if header.fortran_order {
            array.as_standard_layout().into_owned()
        } else {
            array
        })
    }

    pub(crate) fn read_array1(&mut self, name: &str) -> Result<Array1<f32>, VadError> {
        self.read_f32_array(name)
    }

    pub(crate) fn read_array2(&mut self, name: &str) -> Result<Array2<f32>, VadError> {
        self.read_f32_array(name)
    }

    pub(crate) fn read_array3(&mut self, name: &str) -> Result<Array3<f32>, VadError> {
        self.read_f32_array(name)
    }

    /// Reads a 0-D NumPy string array (`<U...`, `>U...`, or `|S...`) such as `config.npy`.
    pub(crate) fn read_string(&mut self, name: &str) -> Result<String, VadError> {
        let bytes = self.read_entry(name)?;
        decode_npy_string(name, &bytes)
    }
}

/// Splits an `.npy` file into its header dictionary text and its payload.
fn split_npy<'a>(name: &str, bytes: &'a [u8]) -> Result<(&'a str, &'a [u8]), VadError> {
    let err = |reason: &str| VadError::archive_msg(format!("array '{name}': {reason}"));

    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(err("invalid NPY magic header"));
    }

    let (header_start, header_len): (usize, usize) = match bytes[6] {
        1 => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(err("truncated NPY v2/v3 header"));
            }
            let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
            (
                12,
                usize::try_from(len).map_err(|_| err("NPY header too long"))?,
            )
        }
        v => {
            return Err(VadError::archive_msg(format!(
                "array '{name}': unsupported NPY format version {v}"
            )))
        }
    };

    let data_offset = header_start
        .checked_add(header_len)
        .filter(|&off| off <= bytes.len())
        .ok_or_else(|| err("truncated NPY header"))?;

    let header = std::str::from_utf8(&bytes[header_start..data_offset])
        .map_err(|_| err("non-UTF-8 NPY header"))?;
    Ok((header, &bytes[data_offset..]))
}

/// Header fields of a `float32` `.npy` entry.
#[derive(Debug)]
struct F32Header {
    shape: Vec<usize>,
    big_endian: bool,
    fortran_order: bool,
}

/// Parses the header of a `float32` `.npy` entry and checks that the payload holds
/// exactly the declared number of elements. Allocation sizes are derived from the
/// payload only after this check passes.
fn parse_f32_npy<'a>(name: &str, bytes: &'a [u8]) -> Result<(F32Header, &'a [u8]), VadError> {
    let (header, payload) = split_npy(name, bytes)?;
    let err = |reason: String| VadError::archive_msg(format!("array '{name}': {reason}"));

    let descr = extract_str_value(header, "descr")
        .ok_or_else(|| err("could not locate 'descr' in header".into()))?;
    let big_endian = match descr {
        "<f4" => false,
        ">f4" => true,
        _ => {
            return Err(err(format!(
                "expected dtype float32 ('<f4' or '>f4'), got '{descr}'"
            )))
        }
    };
    let fortran_order = match value_after_key(header, "fortran_order") {
        Some(v) if v.starts_with("False") => false,
        Some(v) if v.starts_with("True") => true,
        _ => return Err(err("could not parse 'fortran_order' in header".into())),
    };
    let shape =
        extract_shape(header).ok_or_else(|| err("could not parse 'shape' in header".into()))?;
    let expected = shape
        .iter()
        .try_fold(4usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| err(format!("shape {shape:?} overflows")))?;
    if payload.len() != expected {
        return Err(err(format!(
            "shape {shape:?} needs {expected} payload bytes, entry has {}",
            payload.len()
        )));
    }
    Ok((
        F32Header {
            shape,
            big_endian,
            fortran_order,
        },
        payload,
    ))
}

/// Parses a single NumPy `.npy` file whose payload is a Unicode (`<U`/`>U`) or byte (`|S`) string.
pub(crate) fn decode_npy_string(name: &str, bytes: &[u8]) -> Result<String, VadError> {
    let err = |reason: String| VadError::archive_msg(format!("string array '{name}': {reason}"));

    let (header, payload) = split_npy(name, bytes)?;
    let descr = extract_str_value(header, "descr")
        .ok_or_else(|| err(format!("could not locate 'descr' in header: {header}")))?;
    let invalid_descr = || err(format!("invalid descr '{descr}'"));

    if let Some(count_str) = descr.strip_prefix("<U") {
        let count = parse_count(count_str).ok_or_else(invalid_descr)?;
        decode_utf32(name, payload, count, true)
    } else if let Some(count_str) = descr.strip_prefix(">U") {
        let count = parse_count(count_str).ok_or_else(invalid_descr)?;
        decode_utf32(name, payload, count, false)
    } else if let Some(count_str) = descr.strip_prefix("|S") {
        let count = parse_count(count_str).ok_or_else(invalid_descr)?;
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

fn parse_count(s: &str) -> Option<usize> {
    s.parse::<usize>().ok().filter(|&n| n <= MAX_STRING_CHARS)
}

/// Returns the text after `'key':` in an `.npy` header dictionary, with leading
/// whitespace removed.
fn value_after_key<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let quoted = format!("'{key}'");
    let key_idx = header.find(&quoted)?;
    let after_key = &header[key_idx + quoted.len()..];
    let colon_idx = after_key.find(':')?;
    Some(after_key[colon_idx + 1..].trim_start())
}

/// Extracts a quoted string value such as `'descr': '<f4'`.
fn extract_str_value<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let value = value_after_key(header, key)?;
    let quote = value.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &value[1..];
    let end = rest.find(quote)?;
    Some(&rest[..end])
}

/// Extracts `'shape': (a, b, ...)`, accepting `()` and the trailing comma of 1-tuples.
fn extract_shape(header: &str) -> Option<Vec<usize>> {
    let value = value_after_key(header, "shape")?.strip_prefix('(')?;
    let inner = &value[..value.find(')')?];
    inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().ok())
        .collect()
}

fn decode_utf32(
    name: &str,
    payload: &[u8],
    count: usize,
    little_endian: bool,
) -> Result<String, VadError> {
    // `count` is bounded by `MAX_STRING_CHARS`, so this cannot overflow.
    let expected_bytes = count * 4;
    if payload.len() < expected_bytes {
        return Err(VadError::archive_msg(format!(
            "string array '{name}': expected at least {expected_bytes} bytes for {count} UTF-32 chars, got {}",
            payload.len()
        )));
    }
    let mut out = String::with_capacity(count);
    for i in 0..count {
        let bytes = [
            payload[4 * i],
            payload[4 * i + 1],
            payload[4 * i + 2],
            payload[4 * i + 3],
        ];
        let code = if little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        };
        if code == 0 {
            break;
        }
        let ch = char::from_u32(code).ok_or_else(|| {
            VadError::archive_msg(format!(
                "string array '{name}': invalid Unicode scalar value 0x{code:x}"
            ))
        })?;
        out.push(ch);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy(header_dict: &str, payload: &[u8]) -> Vec<u8> {
        let mut header = header_dict.to_string();
        // Pad so that magic(6) + version(2) + len(2) + header is a multiple of 64.
        while (10 + header.len() + 1) & 63 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&u16::try_from(header.len()).unwrap().to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn shape_parsing() {
        let h = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 4), }";
        assert_eq!(extract_shape(h), Some(vec![3, 4]));
        assert_eq!(extract_shape("{'shape': (7,), }"), Some(vec![7]));
        assert_eq!(extract_shape("{'shape': (), }"), Some(vec![]));
        assert_eq!(extract_shape("{'shape': (x,), }"), None);
    }

    #[test]
    fn f32_payload_must_match_declared_shape() {
        let ok = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (2,), }",
            &[0; 8],
        );
        assert!(parse_f32_npy("a", &ok).is_ok());

        // Tiny entry claiming a huge array must be rejected before allocation.
        let huge = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1000000000,), }",
            &[0; 8],
        );
        assert!(matches!(
            parse_f32_npy("a", &huge),
            Err(VadError::InvalidArchive { .. })
        ));

        let overflow = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (18446744073709551615, 2), }",
            &[],
        );
        assert!(parse_f32_npy("a", &overflow).is_err());

        let wrong_dtype = npy(
            "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }",
            &[0; 8],
        );
        assert!(parse_f32_npy("a", &wrong_dtype).is_err());
    }

    /// Wraps `.npy` entries in an in-memory `.npz` archive.
    fn archive(entries: &[(&str, Vec<u8>)]) -> NpzArchive<std::io::Cursor<Vec<u8>>> {
        use std::io::Write;
        let mut zw = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (name, bytes) in entries {
            zw.start_file(format!("{name}.npy"), opts).unwrap();
            zw.write_all(bytes).unwrap();
        }
        NpzArchive::new(zw.finish().unwrap()).unwrap()
    }

    fn f32_bytes(values: &[f32], big_endian: bool) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| {
                if big_endian {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                }
            })
            .collect()
    }

    #[test]
    fn decodes_little_and_big_endian() {
        let values = [1.5_f32, -2.25, 3.0e-7, f32::MAX];
        let le = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }",
            &f32_bytes(&values, false),
        );
        let be = npy(
            "{'descr': '>f4', 'fortran_order': False, 'shape': (4,), }",
            &f32_bytes(&values, true),
        );
        let mut npz = archive(&[("le", le), ("be", be)]);
        assert_eq!(npz.read_array1("le").unwrap().to_vec(), values);
        assert_eq!(npz.read_array1("be").unwrap().to_vec(), values);
    }

    #[test]
    fn fortran_order_is_returned_in_standard_layout() {
        // Logical 2x3 matrix [[1, 2, 3], [4, 5, 6]], stored column by column.
        let c = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }",
            &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], false),
        );
        let f = npy(
            "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }",
            &f32_bytes(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], false),
        );
        let mut npz = archive(&[("c", c), ("f", f)]);
        let c = npz.read_array2("c").unwrap();
        let f = npz.read_array2("f").unwrap();
        assert_eq!(c, f);
        assert_eq!(f[(1, 0)], 4.0);
        // The convolution code relies on contiguous row-major slices.
        assert_eq!(f.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let f3 = npy(
            "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 1, 2), }",
            &f32_bytes(&[1.0, 3.0, 2.0, 4.0], false),
        );
        let a3 = archive(&[("f3", f3)]).read_array3("f3").unwrap();
        assert_eq!(a3.as_slice().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rank_and_header_errors() {
        let two_d = npy(
            "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 2), }",
            &[0; 8],
        );
        let no_order = npy("{'descr': '<f4', 'shape': (2,), }", &[0; 8]);
        let bare_dtype = npy(
            "{'descr': 'f4', 'fortran_order': False, 'shape': (2,), }",
            &[0; 8],
        );
        let mut npz = archive(&[("a", two_d), ("b", no_order), ("c", bare_dtype)]);
        assert!(matches!(
            npz.read_array1("a"),
            Err(VadError::InvalidArchive { .. })
        ));
        assert!(npz.read_array2("a").is_ok());
        assert!(npz.read_array3("a").is_err());
        assert!(npz.read_array1("b").is_err());
        assert!(npz.read_array1("c").is_err());
    }

    #[test]
    fn string_count_is_bounded() {
        let crafted = npy(
            "{'descr': '<U4611686018427387904', 'fortran_order': False, 'shape': (), }",
            &[0; 8],
        );
        assert!(decode_npy_string("config", &crafted).is_err());

        let ok = npy(
            "{'descr': '<U2', 'fortran_order': False, 'shape': (), }",
            &[b'h', 0, 0, 0, b'i', 0, 0, 0],
        );
        assert_eq!(decode_npy_string("config", &ok).unwrap(), "hi");
    }

    #[test]
    fn truncated_headers_are_errors() {
        assert!(decode_npy_string("x", b"").is_err());
        assert!(decode_npy_string("x", b"\x93NUMPY\x01\x00\xff\xff").is_err());
        assert!(decode_npy_string("x", b"\x93NUMPY\x02\x00\xff\xff").is_err());
        assert!(decode_npy_string("x", b"\x93NUMPY\x09\x00\x00\x00").is_err());
    }
}
