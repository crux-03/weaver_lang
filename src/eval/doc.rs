//! Declared inputs, and instantiating a WTN document.
//!
//! Expansion happens once, at instantiation: inputs are bound and checked,
//! the document is evaluated, and what comes out is a plain [`Value`] the
//! host deserializes. Structural validation of that value is deliberately
//! not the language's job — `serde` already describes those types.

use std::collections::BTreeMap;

use super::{EvalContext, EvalOptions, Evaluator};
#[cfg(feature = "wtn")]
use crate::ast::doc::ValueDoc;
use crate::ast::doc::{InputDecl, InputType};
use crate::ast::span::Span;
use crate::ast::value::Value;
use crate::error::{EvalError, EvalErrorKind};
use crate::registry::Registry;

/// Parse and expand a WTN document in one step.
#[cfg(feature = "wtn")]
pub fn expand_value_doc(
    source: &str,
    inputs: &BTreeMap<String, Value>,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<Value, crate::RenderError> {
    let doc = crate::parse_value_doc(source).map_err(crate::RenderError::Parse)?;
    evaluate_value_doc(&doc, inputs, ctx, registry).map_err(crate::RenderError::Eval)
}

/// Expand a parsed document against a set of inputs.
///
/// Every declared input is bound before evaluation: the supplied value if
/// there is one, the declared default otherwise, and an error if neither.
/// The bound set is reachable from the document as the `input` scope —
/// `{{input:characters}}` — which the evaluator owns rather than the host,
/// so declared defaults are applied in one place.
///
/// ```rust
/// use std::collections::BTreeMap;
/// use weaver_lang::{Registry, SimpleContext, Value, expand_value_doc};
///
/// let mut ctx = SimpleContext::new();
/// let value = expand_value_doc(
///     r#"
/// #inputs
/// difficulty: enum("easy", "brutal") = "easy"
///
/// { mode: {{input:difficulty}} }
/// "#,
///     &BTreeMap::new(),
///     &mut ctx,
///     &Registry::new(),
/// )
/// .unwrap();
/// assert_eq!(value.to_json(), r#"{"mode":"easy"}"#);
/// ```
#[cfg(feature = "wtn")]
pub fn evaluate_value_doc(
    doc: &ValueDoc,
    inputs: &BTreeMap<String, Value>,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<Value, EvalError> {
    evaluate_value_doc_with_options(doc, inputs, ctx, registry, EvalOptions::new())
}

#[cfg(feature = "wtn")]
pub fn evaluate_value_doc_with_options(
    doc: &ValueDoc,
    inputs: &BTreeMap<String, Value>,
    ctx: &mut impl EvalContext,
    registry: &Registry,
    options: EvalOptions,
) -> Result<Value, EvalError> {
    let mut evaluator = Evaluator::new(options);
    let bound = bind(&doc.inputs, inputs, &mut evaluator, ctx, registry)?;
    evaluator.inputs = Some(bound);
    evaluator.eval_doc_value(&doc.value, ctx, registry)
}

/// Check supplied values against declarations, without evaluating a
/// document: what a settings form calls before it saves.
///
/// Returns every declared input bound — the supplied value, or the
/// declared default — and fails on a missing, undeclared or ill-typed one.
pub fn bind_inputs(
    decls: &[InputDecl],
    supplied: &BTreeMap<String, Value>,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<BTreeMap<String, Value>, EvalError> {
    bind(
        decls,
        supplied,
        &mut Evaluator::new(EvalOptions::new()),
        ctx,
        registry,
    )
}

/// Bind every declared input, applying defaults and checking values.
pub(super) fn bind(
    decls: &[InputDecl],
    supplied: &BTreeMap<String, Value>,
    evaluator: &mut Evaluator,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<BTreeMap<String, Value>, EvalError> {
    // A value for something the document never declared is a mistake worth
    // reporting: it is either a typo or a stale caller.
    for name in supplied.keys() {
        if !decls.iter().any(|decl| &decl.name == name) {
            return Err(EvalError::new(
                EvalErrorKind::UndefinedVariable,
                format!("no such input: {name}"),
            ));
        }
    }

    let mut bound = BTreeMap::new();
    for decl in decls {
        let value = match supplied.get(&decl.name) {
            Some(value) => value.clone(),
            None => match &decl.default {
                Some(expr) => evaluator.eval_doc_value(expr, ctx, registry)?,
                None => {
                    return Err(EvalError::new(
                        EvalErrorKind::UndefinedVariable,
                        format!("missing required input: {} ({})", decl.name, decl.ty),
                    )
                    .with_span(decl.span));
                }
            },
        };

        check_value(
            &value,
            &decl.ty,
            format_args!("input {}", decl.name),
            decl.span,
            ctx,
            registry,
        )?;
        bound.insert(decl.name.clone(), value);
    }
    Ok(bound)
}

/// Check one value against its declared type.
///
/// The language checks the shapes it named — string, number, bool, enum
/// membership, bounds, list-of, object-of — and hands `Ref<Kind>` to the
/// host, which is the only party that can say whether an id resolves to a
/// live entity. `subject` names what is being checked, for the message.
pub(super) fn check_value(
    value: &Value,
    ty: &InputType,
    subject: std::fmt::Arguments,
    span: Span,
    ctx: &impl EvalContext,
    registry: &Registry,
) -> Result<(), EvalError> {
    let mismatch =
        || Err(EvalError::type_error(&ty.to_string(), value.type_name()).with_span(span));

    match ty {
        InputType::String if !matches!(value, Value::String(_)) => mismatch(),
        InputType::Number if !matches!(value, Value::Number(_)) => mismatch(),
        InputType::Bool if !matches!(value, Value::Bool(_)) => mismatch(),
        InputType::Enum(variants) => match value.as_string() {
            Some(got) if variants.iter().any(|v| v == got) => Ok(()),
            Some(got) => Err(EvalError::new(
                EvalErrorKind::TypeError,
                format!(
                    "{subject}: {got:?} is not one of {}",
                    variants
                        .iter()
                        .map(|v| format!("{v:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
            .with_span(span)),
            None => mismatch(),
        },
        InputType::Range(lo, hi) => match value.as_number() {
            Some(n) if n >= *lo && n <= *hi => Ok(()),
            Some(n) => Err(EvalError::new(
                EvalErrorKind::TypeError,
                format!("{subject}: {n} is outside {ty}"),
            )
            .with_span(span)),
            None => mismatch(),
        },
        InputType::Span(lo, hi) => {
            let map = match value.as_object() {
                Some(map) => map,
                None => return mismatch(),
            };
            let bounds = map
                .get("from")
                .and_then(Value::as_number)
                .zip(map.get("to").and_then(Value::as_number));
            match bounds {
                // Exactly the two handles, in the order they are dragged.
                Some((from, to)) if map.len() == 2 => {
                    let bad = |what: String| {
                        Err(
                            EvalError::new(EvalErrorKind::TypeError, format!("{subject}: {what}"))
                                .with_span(span),
                        )
                    };
                    if from > to {
                        bad(format!("from {from} is above to {to}"))
                    } else if from < *lo || to > *hi {
                        bad(format!("{from} to {to} is outside {ty}"))
                    } else {
                        Ok(())
                    }
                }
                _ => mismatch(),
            }
        }
        InputType::Object(fields) => match value.as_object() {
            Some(map) => {
                for (name, field_ty) in fields {
                    match map.get(name) {
                        Some(field) => check_value(field, field_ty, subject, span, ctx, registry)?,
                        None => {
                            return Err(EvalError::new(
                                EvalErrorKind::TypeError,
                                format!("{subject}: missing field {name} ({field_ty})"),
                            )
                            .with_span(span));
                        }
                    }
                }
                // A field nobody declared is a typo or a stale caller, the
                // same as a value for an input nobody declared.
                match map.keys().find(|k| !fields.iter().any(|(n, _)| n == *k)) {
                    Some(extra) => Err(EvalError::new(
                        EvalErrorKind::TypeError,
                        format!("{subject}: no such field: {extra}"),
                    )
                    .with_span(span)),
                    None => Ok(()),
                }
            }
            None => mismatch(),
        },
        InputType::List(inner) => match value.as_array() {
            Some(items) => {
                for item in items {
                    check_value(item, inner, subject, span, ctx, registry)?;
                }
                Ok(())
            }
            None => mismatch(),
        },
        InputType::Ref(kind) => {
            if !registry.has_kind(kind) {
                return Err(EvalError::new(
                    EvalErrorKind::UndefinedCallable,
                    format!("unknown entity kind: {kind}"),
                )
                .with_span(span));
            }
            ctx.validate_input(kind, value).map_err(|e| {
                if e.span.is_none() {
                    e.with_span(span)
                } else {
                    e
                }
            })
        }
        _ => Ok(()),
    }
}
