use std::fmt;
use std::fs::File;
use std::io::Read as _;
use std::path::Path;

use anyhow::Context as _;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::ImageFormat;
use url::Url;

/// An image encoded for submission with a user message.
#[derive(Clone, PartialEq, Eq)]
pub struct ImageAttachment(Url);

impl ImageAttachment {
    /// Maximum encoded file size before base64 expansion.
    pub const MAX_BYTES: usize = 10 * 1024 * 1024;

    /// Encode a PNG, JPEG, WebP, or GIF attachment from its file bytes.
    #[inline]
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let mime = Self::media_type(bytes)?;
        let url = Url::parse(&format!("data:{mime};base64,{}", STANDARD.encode(bytes)))?;
        Ok(Self(url))
    }

    pub(crate) fn from_data_url(value: &str) -> anyhow::Result<Self> {
        let (mime, payload) = value
            .strip_prefix("data:")
            .and_then(|data| data.split_once(";base64,"))
            .context("expected an inline image data URL")?;
        anyhow::ensure!(
            payload.len() <= Self::MAX_BYTES.div_ceil(3) * 4,
            "image exceeds 10 MiB"
        );
        let bytes = STANDARD.decode(payload).context("invalid image base64")?;
        anyhow::ensure!(
            mime == Self::media_type(&bytes)?,
            "image media type does not match its data"
        );
        Ok(Self(Url::parse(value)?))
    }

    pub(crate) fn into_url(self) -> Url {
        self.0
    }

    fn media_type(bytes: &[u8]) -> anyhow::Result<&'static str> {
        anyhow::ensure!(bytes.len() <= Self::MAX_BYTES, "image exceeds 10 MiB");
        match image::guess_format(bytes) {
            Ok(ImageFormat::Png) => Ok("image/png"),
            Ok(ImageFormat::Jpeg) => Ok("image/jpeg"),
            Ok(ImageFormat::WebP) => Ok("image/webp"),
            Ok(ImageFormat::Gif) => Ok("image/gif"),
            _ => anyhow::bail!("expected a PNG, JPEG, WebP, or GIF image"),
        }
    }

    /// Display a message and its image count without showing image data.
    #[inline]
    pub fn describe(text: &str, count: usize) -> String {
        if count == 0 {
            return text.to_string();
        }
        let label = if count == 1 {
            "[image attachment]".to_string()
        } else {
            format!("[{count} image attachments]")
        };
        if text.trim().is_empty() {
            label
        } else {
            format!("{text}\n{label}")
        }
    }
}

impl TryFrom<&Path> for ImageAttachment {
    type Error = anyhow::Error;

    #[inline]
    fn try_from(path: &Path) -> Result<Self, Self::Error> {
        let read = || {
            let metadata = path.metadata()?;
            anyhow::ensure!(metadata.is_file(), "expected a regular file");
            anyhow::ensure!(metadata.len() <= Self::MAX_BYTES as u64, "image exceeds 10 MiB");
            let mut bytes = Vec::new();
            File::open(path)?
                .take((Self::MAX_BYTES + 1) as u64)
                .read_to_end(&mut bytes)?;
            Self::from_bytes(&bytes)
        };
        read().with_context(|| format!("reading image {}", path.display()))
    }
}

impl fmt::Debug for ImageAttachment {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageAttachment").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_url_requires_matching_image_bytes() {
        let payload = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRosAAAAASUVORK5CYII=";
        let value = format!("data:image/png;base64,{payload}");
        let image = ImageAttachment::from_data_url(&value).expect("valid image data URL");
        assert_eq!(image.into_url().as_str(), value);

        for invalid in [
            "https://example.test/image.png".to_string(),
            "data:image/png;base64,".to_string(),
            "data:image/png;base64,%%%%".to_string(),
            "data:image/png;base64,dGV4dA==".to_string(),
            format!("data:image/jpeg;base64,{payload}"),
            format!("data:image/png;base64,{payload}#fragment"),
            format!("data:image/png;base64,{payload}\n"),
        ] {
            assert!(ImageAttachment::from_data_url(&invalid).is_err(), "{invalid}");
        }
    }
}
