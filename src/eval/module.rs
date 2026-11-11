//! Modules: exported values, and processors written in the language.

use std::collections::BTreeMap;

use super::doc::bind;
use super::{EvalContext, EvalOptions, Evaluator};
use crate::ast::doc::{Export, Module, ModuleProcessor};
use crate::ast::value::Value;
use crate::error::{EvalError, EvalErrorKind};
use crate::registry::{CallArgs, ProcessorSignature, PropertyDef, Registry, ValueType};

/// How deep module processors may call each other.
const MAX_CALL_DEPTH: usize = 64;

/// Every exported value of a module, evaluated.
pub(crate) fn evaluate_module_values(
    module: &Module,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<BTreeMap<String, Value>, EvalError> {
    let mut evaluator = Evaluator::new(EvalOptions::new());
    let mut out = BTreeMap::new();
    for export in &module.exports {
        if let Export::Value { name, value } = export {
            out.insert(
                name.clone(),
                evaluator.eval_doc_value(value, ctx, registry)?,
            );
        }
    }
    Ok(out)
}

impl Evaluator {
    /// Run a module processor. The body sees its parameters as `input` and
    /// nothing of the caller's loop bindings, but shares the caller's limits.
    pub(super) fn call_module_processor(
        &mut self,
        f: &ModuleProcessor,
        namespace: &str,
        args: CallArgs,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Value, EvalError> {
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(EvalError::new(
                EvalErrorKind::ResourceLimit,
                format!("module processors nested deeper than {MAX_CALL_DEPTH} calls"),
            ));
        }
        // Positional arguments are named in parameter order, by the same
        // rules a registered processor follows.
        let signature = ProcessorSignature {
            namespace: namespace.to_string(),
            name: f.name.clone(),
            description: String::new(),
            returns: ValueType::Any,
            properties: f
                .params
                .iter()
                .map(|p| PropertyDef {
                    key: p.name.clone(),
                    description: p.doc.clone().unwrap_or_default(),
                    expected_type: None,
                    required: p.is_required(),
                })
                .collect(),
        };
        let supplied = args
            .into_properties(Some(&signature), namespace, &f.name)?
            .into_iter()
            .collect();

        let scopes = std::mem::take(&mut self.scopes);
        let inputs = self.inputs.take();
        self.call_depth += 1;
        let result = bind(&f.params, &supplied, self, ctx, registry).and_then(|bound| {
            self.inputs = Some(bound);
            self.eval_template_value(&f.body, ctx, registry)
        });
        self.call_depth -= 1;
        self.scopes = scopes;
        self.inputs = inputs;
        result
    }
}
