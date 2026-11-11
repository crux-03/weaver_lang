//! WTN documents: a declared set of inputs and one value.
//!
//! A [`ValueDoc`] is what WTN parses. Its inputs are *declared* rather
//! than discovered, so an instantiation form can be generated from the
//! document instead of authors guessing which fields exist.

use super::expr::Expr;
use super::span::Span;
#[cfg(feature = "modules")]
use super::template::Template;

/// A parsed WTN document.
#[cfg(feature = "wtn")]
#[derive(Debug, Clone)]
pub struct ValueDoc {
    /// Declarations from the `#inputs` block, in source order. Empty when
    /// the document has no block.
    pub inputs: Vec<InputDecl>,
    /// The document's value, evaluated once the inputs are bound.
    pub value: Expr,
}

/// One line of an `#inputs` block: `characters: [Ref<Character>]`.
#[derive(Debug, Clone)]
pub struct InputDecl {
    pub name: String,
    pub ty: InputType,
    /// The expression after `=`. An input without one is required.
    pub default: Option<Expr>,
    /// The `//` lines directly above the declaration, without the `//`.
    pub doc: Option<String>,
    /// The declaration as written, for reporting a bad or missing value
    /// against the line that asked for it.
    pub span: Span,
}

impl InputDecl {
    pub fn is_required(&self) -> bool {
        self.default.is_none()
    }
}

/// A parsed module: named values and processors for a host to expose.
#[cfg(feature = "modules")]
#[derive(Debug, Clone)]
pub struct Module {
    /// In source order. Names are unique.
    pub exports: Vec<Export>,
}

#[cfg(feature = "modules")]
#[derive(Debug, Clone)]
pub enum Export {
    /// `export name = expr`
    Value {
        name: String,
        value: Expr,
        /// The `//` lines directly above the export, without the `//`.
        doc: Option<String>,
        /// The name alone.
        name_span: Span,
        /// The whole export, `export` through the end of the expression.
        span: Span,
    },
    /// `export proc name(params) body {# endproc #}`
    Processor(ModuleProcessor),
}

#[cfg(feature = "modules")]
impl Export {
    pub fn name(&self) -> &str {
        match self {
            Export::Value { name, .. } => name,
            Export::Processor(f) => &f.name,
        }
    }
}

/// A module processor (`export proc`). Its parameters bind the `input` scope of its body,
/// exactly as a WTN document's `#inputs` do.
#[cfg(feature = "modules")]
#[derive(Debug, Clone)]
pub struct ModuleProcessor {
    pub name: String,
    pub params: Vec<InputDecl>,
    /// The type after `->`. A processor without one may return anything.
    pub returns: Option<ReturnType>,
    pub body: Template,
    /// The `//` lines directly above the export, without the `//`.
    pub doc: Option<String>,
    /// The name alone.
    pub name_span: Span,
    /// The signature, `export` through the closing `)` or the return type.
    pub span: Span,
}

/// What a module processor declares after `->`.
#[cfg(feature = "modules")]
#[derive(Debug, Clone, PartialEq)]
pub enum ReturnType {
    /// `-> none` — the processor returns nothing. Not an input type: there
    /// is no form field for the absence of a value.
    None,
    /// Any type an input may declare, checked the same way.
    Value(InputType),
}

/// The closed type vocabulary an input may declare.
///
/// It names a *kind*, not a shape. An entity has several representations in
/// a host application — an id, a full struct, a summary — and this models
/// none of them: the id is the value, and the rest are projections the host
/// resolves. Keeping the vocabulary closed is what lets a UI render
/// `[Ref<Character>]` as a character multi-picker and `enum(...)` as a
/// dropdown.
#[derive(Debug, Clone, PartialEq)]
pub enum InputType {
    String,
    Number,
    Bool,
    /// `enum("easy", "normal", "brutal")` — one of a fixed set of strings.
    Enum(Vec<String>),
    /// `range(0, 10)` — a number inside an inclusive space
    Range(f64, f64),
    /// `span(0, 10)` — a `{from, to}` pair inside an inclusive space
    Span(f64, f64),
    /// `[T]` — a list of the inner type.
    List(Box<InputType>),
    /// `{char: Ref<Character>, talkativeness: number}` — a fixed set of
    /// named fields, in declaration order.
    Object(Vec<(String, InputType)>),
    /// `Ref<Character>` — an id that must resolve to a live entity of that
    /// kind. The kind comes from the host-populated registry, and whether a
    /// given id resolves is answered by
    /// [`EvalContext::validate_input`](crate::EvalContext::validate_input).
    Ref(String),
}

impl std::fmt::Display for InputType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InputType::String => write!(f, "string"),
            InputType::Number => write!(f, "number"),
            InputType::Bool => write!(f, "bool"),
            InputType::Enum(variants) => {
                write!(f, "enum(")?;
                for (i, v) in variants.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{v:?}")?;
                }
                write!(f, ")")
            }
            InputType::Range(lo, hi) => write!(f, "range({lo}, {hi})"),
            InputType::Span(lo, hi) => write!(f, "span({lo}, {hi})"),
            InputType::List(inner) => write!(f, "[{inner}]"),
            InputType::Object(fields) => {
                write!(f, "{{")?;
                for (i, (name, ty)) in fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{name}: {ty}")?;
                }
                write!(f, "}}")
            }
            InputType::Ref(kind) => write!(f, "Ref<{kind}>"),
        }
    }
}
