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
    // Bytes that are not ASCII characters cannot be cut in pairs.
    let hex = s.trim().strip_prefix('#').filter(|h| h.is_ascii())?;
    let rgb = match hex.len() {
        8 => &hex[2..],
        6 => hex,
        _ => return None,
    };
    // The radix parser also takes a sign, which is no digit of a colour.
    if !rgb.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&rgb[i..i + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// The value of the XML attribute `name` on the element `tag` opens.
///
/// The name is matched whole, so `ShortName` does not answer for `Name`.
fn attribute<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let anchor = format!("{name}=\"");
    let whole = |&(i, _): &(usize, &str)| tag[..i].ends_with(|c: char| c.is_ascii_whitespace());
    let i = tag.match_indices(anchor.as_str()).find(whole)?.0 + anchor.len();
    let j = tag[i..].find('"')? + i;
    Some(&tag[i..j])
}

/// The first element `name` in `xml`, as its opening tag, its content and the
/// text after it.
///
/// A longer name that starts with `name` is passed over. An element closed in
/// its own tag has no content, and one never closed runs to the end.
fn next_element<'a>(xml: &'a str, name: &str) -> Option<(&'a str, &'a str, &'a str)> {
    let open = format!("<{name}");
    let at = xml.match_indices(open.as_str()).map(|(i, _)| i).find(|&i| {
        let after = xml.as_bytes().get(i + open.len());
        matches!(after, Some(b'>' | b'/')) || after.is_some_and(u8::is_ascii_whitespace)
    })?;
    let from = &xml[at..];
    let tag_end = from.find('>').map_or(from.len(), |i| i + 1);
    let (tag, rest) = from.split_at(tag_end);
    if tag.ends_with("/>") {
        return Some((tag, "", rest));
    }
    let close = format!("</{name}>");
    match rest.find(close.as_str()) {
        Some(end) => Some((tag, &rest[..end], &rest[end + close.len()..])),
        None => Some((tag, rest, "")),
    }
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

        let attr_name = attribute(tag, "Name").map(str::to_string);
        let key = attr_name
            .clone()
            .or_else(|| attribute(tag, "Id").map(str::to_string))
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

/// The places in `xml` of the first `before` followed by each of `names` and
/// then `after`, found in one pass. The metadata can be megabytes, and the ones
/// that are not there would each cost another.
fn first_of<const N: usize>(xml: &str, before: &str, names: [&str; N], after: char) -> [Option<usize>; N] {
    let mut at = [None; N];
    for (i, _) in xml.match_indices(before) {
        let rest = &xml[i + before.len()..];
        let is = |name: &&str| rest.strip_prefix(*name).is_some_and(|rest| rest.starts_with(after));
        if let Some(k) = names.iter().position(is) {
            at[k] = at[k].or(Some(i));
            if at.iter().all(Option::is_some) {
                break;
            }
        }
    }
    at
}

/// The sizes of the axes `dims`, one where the metadata gives none.
fn sizes<const N: usize>(xml: &str, dims: [&str; N]) -> [u32; N] {
    let at = first_of(xml, "<Size", dims, '>');
    std::array::from_fn(|k| {
        let value = at[k].and_then(|i| find_between(&xml[i..], ">", &format!("</Size{}>", dims[k])));
        value.and_then(|s| s.trim().parse().ok()).unwrap_or(1).max(1)
    })
}

/// Micrometres per pixel for each axis of `ids`, from the metadata's
/// `<Scaling>` block.
///
/// The block lists one `<Distance Id="X">` per axis, whose `<Value>` is in
/// metres. Only that block is read, and a value counts only inside its own
/// `<Distance>`. Other elements carry the same `Id` letters, such as a layer
/// of graphics or a `<Pixel Id="Z">` that counts planes, and a `<Distance>`
/// may hold no value. The first `<Distance>` of an axis is the one that
/// counts. The search stays plain text, since the metadata can be megabytes
/// and is read on every open.
fn scaling_um<const N: usize>(xml: &str, ids: [&str; N]) -> [Option<f64>; N] {
    let mut um = [None; N];
    let Some((_, mut rest, _)) = next_element(xml, "Scaling") else {
        return um;
    };
    let mut seen = [false; N];
    while let Some((tag, body, after)) = next_element(rest, "Distance") {
        rest = after;
        let Some(k) = attribute(tag, "Id").and_then(|id| ids.iter().position(|axis| *axis == id)) else {
            continue;
        };
        if std::mem::replace(&mut seen[k], true) {
            continue;
        }
        let meters = find_between(body, "<Value>", "</Value>").and_then(|v| v.trim().parse::<f64>().ok());
        um[k] = meters.filter(|m| m.is_finite() && *m > 0.0).map(|m| m * 1e6);
        if seen.iter().all(|s| *s) {
            break;
        }
    }
    um
}

fn find_between<'a>(s: &'a str, start: &str, end: &str) -> Option<&'a str> {
    let i = s.find(start)? + start.len();
    let j = s[i..].find(end)? + i;
    Some(&s[i..j])
}

impl CziMeta {
    pub fn parse(xml: &str) -> Self {
        let [size_x, size_y, size_z, size_c, size_t, size_s, size_m] = sizes(xml, ["X", "Y", "Z", "C", "T", "S", "M"]);
        let [mpp_x, mpp_y, mpp_z] = scaling_um(xml, ["X", "Y", "Z"]);
        CziMeta {
            size_x,
            size_y,
            size_z,
            size_c,
            size_t,
            size_s,
            size_m,
            mpp_x,
            mpp_y,
            mpp_z,
            channels: parse_channels(xml),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first element of a name counts, whatever comes before it, and an
    /// axis with none, or with no number, has one plane and no pixel size.
    #[test]
    fn sizes_and_scaling_are_the_first_of_their_names() {
        let xml = r#"<SizeXY>9</SizeXY><Channel Id="Channel:0"/><SizeC> 3 </SizeC><SizeX>640</SizeX><SizeT>x</SizeT><SizeZ>0</SizeZ>
            <SizeX>1</SizeX><Scaling><Distance Id="Y"><Value>2.5E-07</Value></Distance><Distance Id="X"><Value>5e-7</Value></Distance>
            <Distance Id="Y"><Value>1</Value></Distance><Distance Id="Z"><Value>-1</Value></Distance></Scaling><SizeM>7"#;
        let m = CziMeta::parse(xml);
        assert_eq!([m.size_x, m.size_y, m.size_z, m.size_c, m.size_t, m.size_s, m.size_m], [640, 1, 1, 3, 1, 1, 1]);
        assert_eq!((m.mpp_x, m.mpp_y, m.mpp_z), (Some(0.5), Some(0.25), None));
        assert_eq!(CziMeta::parse("").size_x, 1);
    }

    /// A pixel size is the value of a `<Distance>` inside `<Scaling>`. An `Id`
    /// of the same letter on another element gives none, wherever it stands.
    #[test]
    fn a_pixel_size_comes_only_from_a_distance_inside_scaling() {
        let xml = r#"<Layers><Layer Id="X"><Value>3</Value></Layer></Layers>
            <Track Id="Y"/><Value>4</Value><Distance Id="Z"><Value>9</Value></Distance>
            <ScalingMode>Fit</ScalingMode>
            <Scaling><Items>
              <Distance Id="X"><Value>5e-7</Value><DefaultUnitFormat>um</DefaultUnitFormat></Distance>
              <Distance Id="Y"><Value>2.5e-7</Value></Distance>
              <Pixel Id="Z"><Value>1</Value></Pixel>
            </Items></Scaling>
            <Distance Id="Z"><Value>7</Value></Distance>"#;
        let m = CziMeta::parse(xml);
        assert_eq!((m.mpp_x, m.mpp_y, m.mpp_z), (Some(0.5), Some(0.25), None));
        // No scaling block, no pixel size.
        let m = CziMeta::parse(r#"<Distance Id="X"><Value>5e-7</Value></Distance><Scaling/>"#);
        assert_eq!((m.mpp_x, m.mpp_y, m.mpp_z), (None, None, None));
    }

    /// A `<Distance>` without a value has none, and does not take the value
    /// of the element after it.
    #[test]
    fn a_distance_without_a_value_takes_none_from_the_next() {
        let xml = r#"<Scaling><Items><Distance Id="X"/><Distance Id="Y"><Value>2.5e-7</Value></Distance>
            <Distance Id="Z"><DefaultUnitFormat>um</DefaultUnitFormat></Distance>
            <Angle Id="A"><Value>3</Value></Angle></Items></Scaling>"#;
        let m = CziMeta::parse(xml);
        assert_eq!((m.mpp_x, m.mpp_y, m.mpp_z), (None, Some(0.25), None));
        let xml = r#"<Scaling><Items><Distance Id="Z"></Distance><Distance Id="X"><Value>1e-6</Value></Distance></Items></Scaling>"#;
        let m = CziMeta::parse(xml);
        assert_eq!((m.mpp_x, m.mpp_y, m.mpp_z), (Some(1.0), None, None));
    }

    /// An attribute is found by its whole name, so `ShortName` is not `Name`
    /// and `UniqueId` is not `Id`.
    #[test]
    fn an_attribute_is_matched_by_its_whole_name() {
        let tag = r#"<Channel UniqueId="u7" ShortName="AF" Id="Channel:0" Name="Alexa">"#;
        assert_eq!(attribute(tag, "Name"), Some("Alexa"));
        assert_eq!(attribute(tag, "Id"), Some("Channel:0"));
        assert_eq!(attribute(tag, "ShortName"), Some("AF"));
        assert_eq!(attribute(r#"<Channel ShortName="AF">"#, "Name"), None);
        let channels = parse_channels(r#"<Channel ShortName="AF" Name="Alexa"><DyeName>d</DyeName></Channel>"#);
        assert_eq!(channels[0].name.as_deref(), Some("Alexa"));
    }

    /// Each pair of a colour is two hexadecimal digits. A sign is not a digit.
    #[test]
    fn a_colour_with_a_sign_is_no_colour() {
        for bad in ["#+A+B+C", "#FF+A+B+C", "#-1-2-3", "#0x1122"] {
            assert_eq!(parse_argb(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_colour_with_a_wide_character_is_no_colour() {
        // Eight and six bytes, with a character across a pair's edge.
        for bad in ["#F\u{435}00FF7", "#FF0\u{435}F7F", "#000\u{435}F", "#\u{FFFD}\u{FFFD}"] {
            assert_eq!(parse_argb(bad), None, "{bad:?}");
        }
    }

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
