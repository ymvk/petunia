// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Dimension sizes, pixel spacing and channels from the CZI `ImageDocument`.
//!
//! The dimension counts and pixel scaling come from the metadata XML, while the
//! per-tile pixel type and geometry are read from the subblock directory,
//! because a preview subblock can differ from the metadata `PixelType`. This
//! module parses only the scalar facts the container layout needs.

/// Parsed CZI metadata (the fields the reader consumes).
#[derive(Debug, Clone)]
pub struct CziMeta {
    pub size_x: u32,
    pub size_y: u32,
    pub size_z: u32,
    pub size_c: u32,
    pub size_t: u32,
    pub size_s: u32,
    pub size_m: u32,
    /// Micrometres per pixel from `<Scaling>` (metres x 1e6), if present.
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    pub mpp_z: Option<f64>,
    /// One entry per `<Channel>` the XML declares, in declaration order.
    pub channels: Vec<CziChannel>,
}

/// What one `<Channel>` element says about itself.
///
/// Every field is `Option` because a CZI states as much or as little as the
/// acquisition software wrote. A brightfield scan names a channel and gives it
/// no dye; a fluorescence scan usually gives all three.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CziChannel {
    /// `<Name>` where present, else the `Name` attribute.
    ///
    /// The two differ, and the element is the fuller of them. A file whose
    /// attribute reads `AF405` spells the element `Alexa Fluor 405`.
    pub name: Option<String>,
    /// `<Color>`, written `#AARRGGBB`, reduced to RGB.
    pub color: Option<[u8; 3]>,
    /// The fluorophore, from `<DyeName>`, `<Fluor>` or `<ShortName>`.
    pub dye: Option<String>,
}

/// Parse `#AARRGGBB` or `#RRGGBB` into RGB, dropping alpha.
///
/// Alpha is dropped rather than carried because [`petunia_core::ChannelDesc`]
/// holds a display colour, and a per-channel opacity is a compositing choice a
/// viewer makes rather than something the slide measured.
fn parse_argb(s: &str) -> Option<[u8; 3]> {
    let hex = s.trim().strip_prefix('#')?;
    let rgb = match hex.len() {
        8 => &hex[2..],
        6 => hex,
        _ => return None,
    };
    let byte = |i: usize| u8::from_str_radix(&rgb[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// The value of an XML attribute on the element `tag` opens.
fn attribute(tag: &str, name: &str) -> Option<String> {
    let anchor = format!("{name}=\"");
    let i = tag.find(&anchor)? + anchor.len();
    let j = tag[i..].find('"')? + i;
    Some(tag[i..j].to_string())
}

/// Every `<Channel>` block in `xml`, merged by the `Name` attribute.
///
/// A CZI repeats its channel list in several places, being the display
/// settings, the experiment block, and the image's own dimension list. Each
/// copy carries a different subset, so the colour and the dye usually sit in
/// different blocks from the fullest name. The `Name` attribute is on all of
/// them and is what joins them; first non-empty value wins per field, and
/// first-seen order is the channel order.
fn parse_channels(xml: &str) -> Vec<CziChannel> {
    let mut keys: Vec<String> = Vec::new();
    let mut out: Vec<CziChannel> = Vec::new();
    let mut cursor = 0;

    while let Some(rel) = xml[cursor..].find("<Channel") {
        let start = cursor + rel;
        // `<Channels>` and `<ChannelSetup>` also start with `<Channel`.
        let after = xml[start + "<Channel".len()..].chars().next();
        if !matches!(after, Some(' ') | Some('>')) {
            cursor = start + "<Channel".len();
            continue;
        }
        // A self-closing `<Channel .../>` is the whole block, and an
        // unterminated one runs to the end of the document. Neither has a
        // `</Channel>` to find, and reading past the end is what a naive
        // `find` plus one does.
        let tag_end = xml[start..].find('>').map_or(xml.len(), |i| start + i + 1);
        let self_closing = xml[start..tag_end].ends_with("/>");
        let block_end = if self_closing {
            tag_end
        } else {
            xml[start..]
                .find("</Channel>")
                .map(|e| start + e)
                .unwrap_or(xml.len())
        };
        let block = &xml[start..block_end];
        let tag = &xml[start..tag_end];

        let attr_name = attribute(tag, "Name");
        let key = attr_name
            .clone()
            .or_else(|| attribute(tag, "Id"))
            .unwrap_or_else(|| format!("#{}", out.len()));
        let slot = match keys.iter().position(|k| *k == key) {
            Some(i) => i,
            None => {
                keys.push(key);
                out.push(CziChannel::default());
                out.len() - 1
            }
        };

        let element = |name: &str| {
            find_between(block, &format!("<{name}>"), &format!("</{name}>"))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let entry = &mut out[slot];
        if entry.name.is_none() {
            entry.name = element("Name").or(attr_name);
        }
        if entry.color.is_none() {
            entry.color = element("Color").as_deref().and_then(parse_argb);
        }
        if entry.dye.is_none() {
            entry.dye = element("DyeName").or_else(|| element("Fluor"));
        }
        cursor = block_end.max(tag_end).min(xml.len());
        if cursor >= xml.len() {
            break;
        }
    }
    out
}

fn size(xml: &str, dim: &str) -> u32 {
    let needle = format!("<Size{dim}>");
    let end = format!("</Size{dim}>");
    find_between(xml, &needle, &end)
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1)
        .max(1)
}

/// `<Distance Id="X"> ... <Value>metres</Value>` -> micrometres per pixel.
fn scaling_um(xml: &str, id: &str) -> Option<f64> {
    let anchor = format!("Id=\"{id}\"");
    let at = xml.find(&anchor)?;
    // the <Value> after this Distance element
    let rest = &xml[at..];
    let v = find_between(rest, "<Value>", "</Value>")?;
    let meters: f64 = v.trim().parse().ok()?;
    if meters.is_finite() && meters > 0.0 {
        Some(meters * 1e6)
    } else {
        None
    }
}

fn find_between<'a>(s: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let i = s.find(start)? + start.len();
    let j = s[i..].find(end)? + i;
    Some(&s[i..j])
}

impl CziMeta {
    pub fn parse(xml: &str) -> Self {
        CziMeta {
            size_x: size(xml, "X"),
            size_y: size(xml, "Y"),
            size_z: size(xml, "Z"),
            size_c: size(xml, "C"),
            size_t: size(xml, "T"),
            size_s: size(xml, "S"),
            size_m: size(xml, "M"),
            mpp_x: scaling_um(xml, "X"),
            mpp_y: scaling_um(xml, "Y"),
            mpp_z: scaling_um(xml, "Z"),
            channels: parse_channels(xml),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argb_drops_alpha_and_bare_rgb_parses() {
        assert_eq!(parse_argb("#FF00FF5B"), Some([0x00, 0xFF, 0x5B]));
        assert_eq!(parse_argb("#00FF5B"), Some([0x00, 0xFF, 0x5B]));
        assert_eq!(parse_argb("00FF5B"), None);
        assert_eq!(parse_argb("#FFF"), None);
        assert_eq!(parse_argb("#GGFF5B"), None);
    }

    /// The layout a real file has. The display settings carry the fullest name
    /// and the colour, the image's dimension list carries the dye, and the
    /// `Name` attribute is what joins the two.
    #[test]
    fn channel_blocks_merge_on_the_name_attribute() {
        let xml = r#"
          <DisplaySetting><Channels>
            <Channel Name="AF405"><Name>Alexa Fluor 405</Name>
              <Color>#FF1B00FF</Color></Channel>
          </Channels></DisplaySetting>
          <Dimensions><Channels>
            <Channel Id="Channel:0" Name="AF405">
              <DyeName>Alexa Fluor 405</DyeName></Channel>
          </Channels></Dimensions>"#;
        let channels = parse_channels(xml);
        assert_eq!(channels.len(), 1, "{channels:?}");
        assert_eq!(channels[0].name.as_deref(), Some("Alexa Fluor 405"));
        assert_eq!(channels[0].color, Some([0x1B, 0x00, 0xFF]));
        assert_eq!(channels[0].dye.as_deref(), Some("Alexa Fluor 405"));
    }

    /// `<Channels>` and `<ChannelSetup>` both start with `<Channel`, and
    /// treating either as a channel would invent one.
    #[test]
    fn a_longer_tag_beginning_with_channel_is_not_a_channel() {
        let channels = parse_channels(
            r#"<Channels><ChannelSetup Id="x"/><Channel Name="a"/></Channels>"#,
        );
        assert_eq!(channels.len(), 1);
        assert_eq!(channels[0].name.as_deref(), Some("a"));
    }

    /// A channel with nothing but a dye still counts, because that dye is a
    /// fact the file states and the reader was dropping.
    #[test]
    fn a_dye_only_channel_is_kept() {
        let channels =
            parse_channels(r#"<Channel Id="Channel:0" Name="C1"><DyeName>Dye1</DyeName></Channel>"#);
        assert_eq!(channels.len(), 1);
        assert_eq!(channels[0].dye.as_deref(), Some("Dye1"));
        assert_eq!(channels[0].name.as_deref(), Some("C1"));
    }
}
