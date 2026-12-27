// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Procedural macros for petunia.
//!
//! [`x86_v3_copy!`] compiles some of a crate's modules a second time for
//! x86-64-v3 and adds functions that run that copy on a CPU that has it.
//! [`x86_v3_stamp!`] does the compiling-again part, one module at a time.

use std::collections::HashSet;
use std::path::{Path as FsPath, PathBuf};

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::quote;
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::visit_mut::{self, VisitMut};
use syn::{
    Attribute, FnArg, Ident, ImplItemFn, Item, ItemFn, ItemImpl, ItemMod, ItemTrait, ItemUse, LitStr, Pat, Path,
    PathSegment, Signature, Token, UsePath, UseTree, Visibility, bracketed,
};

/// The features x86-64-v3 adds to the x86-64 baseline, the ones the copy is
/// compiled for and the dispatch checks.
const FEATURES: &[&str] = &[
    "avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "popcnt", "sse3", "sse4.1", "sse4.2", "ssse3",
];

/// Compile the modules named a second time for x86-64-v3, and add functions
/// that run that copy on a CPU that has it.
///
/// ```ignore
/// petunia_macros::x86_v3_copy! {
///     mod v3 = [bits, decode, reconstruct];
///     /// Decode a codestream, on the copy where the CPU has x86-64-v3.
///     fn decode_codestream = decode::decode_codestream;
/// }
/// ```
///
/// Invoked at the crate root, it declares each module, `src/<name>.rs` or
/// `src/<name>/mod.rs`, a second time under `mod v3` on x86_64, from the same
/// file. In the copy every function carries `#[target_feature]` for the
/// features of x86-64-v3, so the copy is the code a whole build for that CPU
/// level makes of those modules, inlining included. Three kinds of function
/// are left as they are. A `const fn` cannot carry the attribute, nor can a
/// trait's method, and a function marked `#[inline(always)]` is inlined into
/// its callers and takes their features there.
///
/// Each copied module wraps all its items in `x86_v3_items! { ... }`, below
/// its `//!` docs and inner attributes, and the crate root defines that macro
/// as a pass-through before it declares the modules:
///
/// ```ignore
/// macro_rules! x86_v3_items { ($($t:tt)*) => { $($t)* } }
/// mod decode;
/// ```
///
/// Inside the copy the same name stamps the items instead, through
/// [`x86_v3_stamp!`]. The compiler reads the module's file for both, so the
/// copy keeps the file's spans, and a panic, a backtrace or a debugger in the
/// copy names the real file and line. A module that wraps none of its items is
/// written out again in the copy instead, where a location is that of the
/// [`x86_v3_copy!`] call, as the crates published before 0.1.3 expect. One that
/// wraps some of them is refused, as the rest would carry no features.
///
/// A path from one copied module to another leads to the copy, so a type
/// defined in a copied module is another type in the copy, with its own
/// statics and thread-locals. What the copy's entry points take and return
/// must therefore come from modules that are not copied, and so must any
/// state the two copies share. The copy leaves out items under
/// `#[cfg(test)]`. A module declared in a copied file must be written inline.
///
/// Each `fn name = module::function;` line adds a function `name` with the
/// signature and the lint allowances of `module::function`. It calls the copy's `function` when the
/// CPU reports every feature of x86-64-v3, and the original otherwise. The
/// signature is written at the crate root, so the paths in it must resolve
/// there, and its arguments must be plain names. On a target other than
/// x86_64 the function calls the original and there is no copy.
#[proc_macro]
pub fn x86_v3_copy(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as Input);
    match expand(&input) {
        Ok(tokens) => tokens.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

struct Input {
    copy: Ident,
    modules: Vec<Ident>,
    entries: Vec<Entry>,
}

struct Entry {
    attrs: Vec<Attribute>,
    vis: Visibility,
    name: Ident,
    module: Ident,
    function: Ident,
}

impl Parse for Input {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        input.parse::<Token![mod]>()?;
        let copy = input.parse()?;
        input.parse::<Token![=]>()?;
        let list;
        bracketed!(list in input);
        let modules = Punctuated::<Ident, Token![,]>::parse_terminated(&list)?.into_iter().collect();
        input.parse::<Token![;]>()?;
        let mut entries = Vec::new();
        while !input.is_empty() {
            let attrs = input.call(Attribute::parse_outer)?;
            let vis = input.parse()?;
            input.parse::<Token![fn]>()?;
            let name = input.parse()?;
            input.parse::<Token![=]>()?;
            let module = input.parse()?;
            input.parse::<Token![::]>()?;
            let function = input.parse()?;
            input.parse::<Token![;]>()?;
            entries.push(Entry { attrs, vis, name, module, function });
        }
        Ok(Input { copy, modules, entries })
    }
}

fn expand(input: &Input) -> syn::Result<TokenStream2> {
    let root = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| syn::Error::new(Span::call_site(), "CARGO_MANIFEST_DIR is not set"))?;
    let copy = &input.copy;
    let names = &input.modules;
    let mut files = Vec::new();
    let mut modules = Vec::new();
    for m in &input.modules {
        let (path, items, wrapped) = read_module(&root, m)?;
        if !wrapped {
            let stamped = stamped_items(copy, &names.iter().map(Ident::to_string).collect(), items.clone());
            modules.push(quote! { pub mod #m { #(#stamped)* } });
            files.push((m, items));
            continue;
        }
        // Relative to `src`, which the `#[path]` on the copy below makes the
        // copy's directory, so a location prints as the original's does.
        let rel = path.strip_prefix(root.join("src")).unwrap_or(&path);
        let rel = LitStr::new(&rel.display().to_string(), Span::call_site());
        modules.push(quote! { #[path = #rel] pub mod #m; });
        files.push((m, items));
    }

    let mut entries = Vec::new();
    for e in &input.entries {
        let Some((_, file)) = files.iter().find(|(m, _)| **m == e.module) else {
            return Err(syn::Error::new(e.module.span(), "not one of the copied modules"));
        };
        let found = file.iter().find_map(|i| match i {
            Item::Fn(f) if f.sig.ident == e.function => Some(f),
            _ => None,
        });
        let Some(f) = found else {
            return Err(syn::Error::new(
                e.function.span(),
                format!("no function `{}` at the top of module `{}`", e.function, e.module),
            ));
        };
        let mut sig = f.sig.clone();
        sig.ident = e.name.clone();
        let mut args = Vec::new();
        for arg in &mut sig.inputs {
            match arg {
                FnArg::Typed(t) => match &mut *t.pat {
                    Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() => {
                        p.mutability = None;
                        args.push(p.ident.clone());
                    }
                    other => return Err(syn::Error::new_spanned(other, "an entry's arguments must be plain names")),
                },
                FnArg::Receiver(r) => return Err(syn::Error::new_spanned(r, "an entry cannot be a method")),
            }
        }
        // The original's lint allowances hold for a function of its signature.
        let allows = f.attrs.iter().filter(|a| a.path().is_ident("allow") || a.path().is_ident("expect"));
        let (attrs, vis, m, function) = (&e.attrs, &e.vis, &e.module, &e.function);
        let detect = FEATURES.iter().map(|f| {
            let f = LitStr::new(f, Span::call_site());
            quote! { ::std::is_x86_feature_detected!(#f) }
        });
        entries.push(quote! {
            #(#attrs)*
            #(#allows)*
            #vis #sig {
                #[cfg(target_arch = "x86_64")]
                {
                    if #(#detect)&&* {
                        // SAFETY: every function of the copy that carries
                        // `target_feature` names the features just detected,
                        // and the copy is a private module reached only
                        // through functions like this one.
                        return unsafe { crate::#copy::#m::#function(#(#args),*) };
                    }
                }
                crate::#m::#function(#(#args),*)
            }
        });
    }

    Ok(quote! {
        #[cfg(target_arch = "x86_64")]
        #[doc(hidden)]
        #[allow(dead_code, unused_imports, clippy::all)]
        // Without it the modules below would be looked for under `src/v3/`.
        #[path = "."]
        mod #copy {
            // Shadows the crate root's pass-through for the files declared
            // below, which are the copied modules read a second time.
            macro_rules! x86_v3_items {
                ($($items:tt)*) => {
                    ::petunia_macros::x86_v3_stamp! { [#copy; #(#names),*] $($items)* }
                };
            }
            #(#modules)*
        }
        #(#entries)*
    })
}

/// The file of module `m` of the crate at `root`, its items, and whether an
/// `x86_v3_items!` wraps them.
fn read_module(root: &FsPath, m: &Ident) -> syn::Result<(PathBuf, Vec<Item>, bool)> {
    let flat = root.join("src").join(format!("{m}.rs"));
    let path = if flat.exists() { flat } else { root.join("src").join(m.to_string()).join("mod.rs") };
    let text = std::fs::read_to_string(&path)
        .map_err(|e| syn::Error::new(m.span(), format!("reading {}: {e}", path.display())))?;
    let file = syn::parse_file(&text)
        .map_err(|e| syn::Error::new(m.span(), format!("parsing {}: {e}", path.display())))?;
    let wraps = |item: &Item| matches!(item, Item::Macro(mac) if mac.mac.path.is_ident("x86_v3_items"));
    if !file.items.iter().any(wraps) {
        return Ok((path, file.items, false));
    }
    let [Item::Macro(mac)] = file.items.as_slice() else {
        return Err(syn::Error::new(
            m.span(),
            format!(
                "{} must wrap all its items in one `x86_v3_items! {{ ... }}`, or the rest carry no features",
                path.display()
            ),
        ));
    };
    let items = mac
        .mac
        .parse_body_with(Items::parse)
        .map_err(|e| syn::Error::new(m.span(), format!("parsing {}: {e}", path.display())))?;
    Ok((path, items.0, true))
}

/// The items of a module, with no inner attributes.
struct Items(Vec<Item>);

impl Parse for Items {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Items(items))
    }
}

/// What the copy's `x86_v3_items!` hands [`x86_v3_stamp!`]: the copy's name,
/// the copied modules, and one module's items.
struct StampInput {
    copy: Ident,
    names: HashSet<String>,
    items: Vec<Item>,
}

impl Parse for StampInput {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let head;
        bracketed!(head in input);
        let copy = head.parse()?;
        head.parse::<Token![;]>()?;
        let names = Punctuated::<Ident, Token![,]>::parse_terminated(&head)?.iter().map(Ident::to_string).collect();
        let Items(items) = input.parse()?;
        Ok(StampInput { copy, names, items })
    }
}

/// The items of one copied module, as the copy compiles them: every function
/// carries the features of x86-64-v3, the paths to other copied modules lead
/// into the copy, and the items only tests compile are left out.
///
/// Reached only through the `x86_v3_items!` that [`x86_v3_copy!`] defines
/// inside the copy. The items keep the spans of the file they came from.
#[doc(hidden)]
#[proc_macro]
pub fn x86_v3_stamp(input: TokenStream) -> TokenStream {
    let StampInput { copy, names, items } = syn::parse_macro_input!(input as StampInput);
    let items = stamped_items(&copy, &names, items);
    quote!(#(#items)*).into()
}

/// `items` as the copy named `copy` compiles them, among the modules `names`.
fn stamped_items(copy: &Ident, names: &HashSet<String>, mut items: Vec<Item>) -> Vec<Item> {
    strip_tests(&mut items);
    let mut copier = Copier { names, copy, depth: 0, in_trait: false };
    for item in &mut items {
        copier.visit_item_mut(item);
    }
    items
}

/// Whether `attrs` hold `#[cfg(test)]`.
fn is_test_only(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("cfg") && a.parse_args::<Ident>().is_ok_and(|i| i == "test"))
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(i) => &i.attrs,
        Item::Enum(i) => &i.attrs,
        Item::ExternCrate(i) => &i.attrs,
        Item::Fn(i) => &i.attrs,
        Item::ForeignMod(i) => &i.attrs,
        Item::Impl(i) => &i.attrs,
        Item::Macro(i) => &i.attrs,
        Item::Mod(i) => &i.attrs,
        Item::Static(i) => &i.attrs,
        Item::Struct(i) => &i.attrs,
        Item::Trait(i) => &i.attrs,
        Item::TraitAlias(i) => &i.attrs,
        Item::Type(i) => &i.attrs,
        Item::Union(i) => &i.attrs,
        Item::Use(i) => &i.attrs,
        _ => &[],
    }
}

/// Drop the items only tests compile.
fn strip_tests(items: &mut Vec<Item>) {
    items.retain(|i| !is_test_only(item_attrs(i)));
}

fn is_inline_always(a: &Attribute) -> bool {
    a.path().is_ident("inline") && a.parse_args::<Ident>().is_ok_and(|i| i == "always")
}

/// Mark a function of the copy as compiled for x86-64-v3, unless it is one of
/// the kinds left as they are. The copy needs no copies of its own, so an
/// attribute that makes them is dropped.
fn stamp(attrs: &mut Vec<Attribute>, sig: &Signature) {
    attrs.retain(|a| a.path().segments.first().is_none_or(|s| s.ident != "multiversion"));
    if sig.constness.is_some() || attrs.iter().any(is_inline_always) {
        return;
    }
    let features = LitStr::new(&FEATURES.join(","), Span::call_site());
    attrs.push(syn::parse_quote!(#[target_feature(enable = #features)]));
}

/// Rewrites a copied module, so that its functions take the features and its
/// paths to other copied modules lead into the copy.
struct Copier<'a> {
    names: &'a HashSet<String>,
    copy: &'a Ident,
    /// How many inline modules deep in the file the visit is.
    depth: usize,
    /// Whether the visit is inside a trait or a trait's impl, whose methods
    /// cannot carry the features.
    in_trait: bool,
}

impl Copier<'_> {
    fn copied(&self, ident: &Ident) -> bool {
        self.names.contains(&ident.to_string())
    }

    /// `crate::m` to `crate::copy::m` for a copied `m`, after a `super` that
    /// leaves the file is read as the crate root it named.
    fn rewrite_path(&self, p: &mut Path) {
        if p.leading_colon.is_some() {
            return;
        }
        let supers = p.segments.iter().take_while(|s| s.ident == "super").count();
        if supers > self.depth {
            let rest: Vec<PathSegment> = p.segments.iter().skip(supers).cloned().collect();
            let krate = PathSegment::from(Ident::new("crate", p.segments[0].ident.span()));
            p.segments = std::iter::once(krate).chain(rest).collect();
        }
        if p.segments.len() >= 2 && p.segments[0].ident == "crate" && self.copied(&p.segments[1].ident) {
            p.segments.insert(1, PathSegment::from(self.copy.clone()));
        }
    }

    /// [`Copier::rewrite_path`] for the tree of a `use`.
    fn rewrite_use(&self, tree: &mut UseTree) {
        let mut supers = 0;
        let mut t = &*tree;
        while let UseTree::Path(p) = t
            && p.ident == "super"
        {
            supers += 1;
            t = &p.tree;
        }
        if supers > self.depth {
            let mut rest = tree.clone();
            for _ in 0..supers {
                if let UseTree::Path(p) = rest {
                    rest = *p.tree;
                }
            }
            let ident = Ident::new("crate", Span::call_site());
            *tree = UseTree::Path(UsePath { ident, colon2_token: Default::default(), tree: Box::new(rest) });
        }
        if let UseTree::Path(p) = tree
            && p.ident == "crate"
        {
            self.prefix_copied(&mut p.tree);
        }
    }

    /// Put the copy's name before every branch of `tree`, the part of a `use`
    /// after `crate::`, that starts at a copied module.
    fn prefix_copied(&self, tree: &mut UseTree) {
        if let UseTree::Group(g) = tree {
            for t in &mut g.items {
                self.prefix_copied(t);
            }
            return;
        }
        let first = match &*tree {
            UseTree::Path(p) => Some(&p.ident),
            UseTree::Name(n) => Some(&n.ident),
            UseTree::Rename(r) => Some(&r.ident),
            UseTree::Glob(_) | UseTree::Group(_) => None,
        };
        if first.is_some_and(|i| self.copied(i)) {
            let inner = tree.clone();
            *tree = UseTree::Path(UsePath { ident: self.copy.clone(), colon2_token: Default::default(), tree: Box::new(inner) });
        }
    }
}

impl VisitMut for Copier<'_> {
    fn visit_item_mod_mut(&mut self, m: &mut ItemMod) {
        if let Some((_, items)) = &mut m.content {
            strip_tests(items);
        }
        self.depth += 1;
        visit_mut::visit_item_mod_mut(self, m);
        self.depth -= 1;
    }

    fn visit_item_impl_mut(&mut self, i: &mut ItemImpl) {
        let was = std::mem::replace(&mut self.in_trait, i.trait_.is_some());
        visit_mut::visit_item_impl_mut(self, i);
        self.in_trait = was;
    }

    fn visit_item_trait_mut(&mut self, t: &mut ItemTrait) {
        let was = std::mem::replace(&mut self.in_trait, true);
        visit_mut::visit_item_trait_mut(self, t);
        self.in_trait = was;
    }

    fn visit_item_fn_mut(&mut self, f: &mut ItemFn) {
        stamp(&mut f.attrs, &f.sig);
        let was = std::mem::replace(&mut self.in_trait, false);
        visit_mut::visit_item_fn_mut(self, f);
        self.in_trait = was;
    }

    fn visit_impl_item_fn_mut(&mut self, f: &mut ImplItemFn) {
        if !self.in_trait {
            stamp(&mut f.attrs, &f.sig);
        }
        let was = std::mem::replace(&mut self.in_trait, false);
        visit_mut::visit_impl_item_fn_mut(self, f);
        self.in_trait = was;
    }

    fn visit_attribute_mut(&mut self, _: &mut Attribute) {}

    fn visit_path_mut(&mut self, p: &mut Path) {
        self.rewrite_path(p);
        visit_mut::visit_path_mut(self, p);
    }

    fn visit_item_use_mut(&mut self, u: &mut ItemUse) {
        if u.leading_colon.is_none() {
            self.rewrite_use(&mut u.tree);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The copy of `source`, a module of a crate whose copied modules are
    /// `a` and `b`, printed.
    fn copy_of(source: &str) -> String {
        let names: HashSet<String> = ["a", "b"].iter().map(|s| (*s).to_string()).collect();
        let copy = Ident::new("v3", Span::call_site());
        let mut file = syn::parse_file(source).unwrap();
        strip_tests(&mut file.items);
        let mut copier = Copier { names: &names, copy: &copy, depth: 0, in_trait: false };
        for item in &mut file.items {
            copier.visit_item_mut(item);
        }
        let items = &file.items;
        quote!(#(#items)*).to_string()
    }

    #[test]
    fn paths_to_copied_modules_lead_into_the_copy() {
        let out = copy_of(
            "use crate::a::X; use crate::{b, c::Y, a::{Z, W}}; use super::b::V; use super::c::U;
             fn f() -> crate::a::X { crate::c::g(); super::a::h(); self::k() }",
        );
        assert!(out.contains("use crate :: v3 :: a :: X ;"), "{out}");
        assert!(out.contains("use crate :: { v3 :: b , c :: Y , v3 :: a :: { Z , W } } ;"), "{out}");
        assert!(out.contains("use crate :: v3 :: b :: V ;"), "{out}");
        assert!(out.contains("use crate :: c :: U ;"), "{out}");
        assert!(out.contains("-> crate :: v3 :: a :: X"), "{out}");
        assert!(out.contains("crate :: c :: g ()"), "{out}");
        assert!(out.contains("crate :: v3 :: a :: h ()"), "{out}");
        assert!(out.contains("self :: k ()"), "{out}");
    }

    #[test]
    fn super_inside_an_inline_module_stays_in_the_file() {
        let out = copy_of("mod inner { use super::T; fn f() { super::super::a::g(); } }");
        assert!(out.contains("use super :: T ;"), "{out}");
        assert!(out.contains("crate :: v3 :: a :: g ()"), "{out}");
    }

    #[test]
    fn functions_take_the_features_but_not_every_kind() {
        let out = copy_of(
            "fn plain() {}
             const fn constant() {}
             #[inline(always)] fn forced() {}
             struct S;
             impl S { fn method(&self) { fn nested() {} } }
             impl Default for S { fn default() -> Self { S } }
             trait T { fn provided(&self) {} }
             #[multiversion::multiversion(targets(\"x86_64+avx2\"))] fn cloned() {}",
        );
        let stamped = |name: &str| {
            let at = out.find(&format!("fn {name}")).unwrap();
            out[..at].rsplit("fn ").next().unwrap().contains("target_feature")
        };
        assert!(stamped("plain"), "{out}");
        assert!(!stamped("constant"), "{out}");
        assert!(!stamped("forced"), "{out}");
        assert!(stamped("method"), "{out}");
        assert!(stamped("nested"), "{out}");
        assert!(!stamped("default"), "{out}");
        assert!(!stamped("provided"), "{out}");
        assert!(stamped("cloned") && !out.contains("multiversion"), "{out}");
        assert!(out.contains("enable = \"avx,avx2,bmi1,bmi2,f16c,fma,lzcnt,movbe,popcnt,sse3,sse4.1,sse4.2,ssse3\""));
    }

    /// A crate root with `src/<name>.rs` for each `(name, source)`, in a
    /// directory of its own under the system's temporary directory.
    fn crate_with(tag: &str, files: &[(&str, &str)]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("petunia-macros-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(root.join("src")).unwrap();
        for (name, source) in files {
            std::fs::write(root.join("src").join(format!("{name}.rs")), source).unwrap();
        }
        root
    }

    #[test]
    fn a_wrapped_module_yields_its_items() {
        let root = crate_with("wrapped", &[("a", "//! Docs.\nx86_v3_items! {\nuse crate::b::X;\npub fn f() {}\n}\n")]);
        let (path, items, wrapped) = read_module(&root, &Ident::new("a", Span::call_site())).unwrap();
        assert_eq!(path, root.join("src").join("a.rs"));
        assert!(wrapped);
        assert_eq!(items.len(), 2);
        assert!(matches!(&items[1], Item::Fn(f) if f.sig.ident == "f"));
        std::fs::remove_dir_all(&root).ok();
    }

    /// The crates published as 0.1.2 wrap nothing, and a fresh build of one
    /// takes the newest release of this crate.
    #[test]
    fn a_module_that_wraps_nothing_is_stamped_where_the_copy_is() {
        let source = "pub fn f() { crate::a::g() }\nfn g() {}\n#[cfg(test)] mod tests {}\n";
        let root = crate_with("bare", &[("a", source)]);
        let (_, items, wrapped) = read_module(&root, &Ident::new("a", Span::call_site())).unwrap();
        assert!(!wrapped);
        let stamped = stamped_items(&Ident::new("v3", Span::call_site()), &["a".to_string()].into(), items);
        let out = quote!(#(#stamped)*).to_string();
        assert_eq!(out.matches("target_feature").count(), 2, "{out}");
        assert!(out.contains("crate :: v3 :: a :: g"), "{out}");
        assert!(!out.contains("tests"), "{out}");
        std::fs::remove_dir_all(&root).ok();
    }

    /// The items left out would carry no features, and nothing else would say so.
    #[test]
    fn a_module_that_wraps_some_of_its_items_is_refused() {
        let bare = "x86_v3_items! { fn g() {} }\nfn h() {}\n";
        let twice = "x86_v3_items! { fn g() {} }\nx86_v3_items! { fn h() {} }\n";
        let root = crate_with("partly", &[("a", bare), ("b", twice)]);
        for name in ["a", "b"] {
            let Err(err) = read_module(&root, &Ident::new(name, Span::call_site())) else {
                panic!("{name}: a partly wrapped module was accepted");
            };
            assert!(err.to_string().contains("must wrap all its items"), "{name}: {err}");
        }
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn the_stamp_input_names_the_copy_and_the_copied_modules() {
        let input: StampInput = syn::parse_str("[v3; a, b] fn f() {} #[cfg(test)] mod t {}").unwrap();
        assert_eq!(input.copy, "v3");
        assert_eq!(input.names, ["a", "b"].iter().map(|s| (*s).to_string()).collect());
        assert_eq!(input.items.len(), 2);
    }

    #[test]
    fn tests_are_left_out() {
        let out = copy_of("fn kept() {} #[cfg(test)] mod tests { fn gone() {} } mod m { #[cfg(test)] fn also_gone() {} }");
        assert!(out.contains("kept"), "{out}");
        assert!(!out.contains("gone"), "{out}");
    }
}
