//! Template evaluation engine.
//!
//! The evaluator walks a parsed [`Template`] AST and produces a string
//! output. It resolves variables and dispatches processor/command calls
//! through the provided [`EvalContext`] and [`Registry`].
//!
//! Temporary scopes (e.g. `foreach` loop bindings) are managed internally.
//! The host's `EvalContext` only sees named scope operations like `"global"`
//! and `"local"`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ast::expr::*;
use crate::ast::template::*;
use crate::ast::value::Value;
use crate::error::{EvalError, EvalErrorKind};
use crate::registry::{CallArgs, Registry};

mod context;
#[cfg(feature = "inputs")]
mod doc;
#[cfg(feature = "modules")]
mod module;

pub use context::{EvalContext, SimpleContext};
#[cfg(feature = "inputs")]
pub use doc::bind_inputs;
#[cfg(feature = "wtn")]
pub use doc::{evaluate_value_doc, evaluate_value_doc_with_options, expand_value_doc};
#[cfg(feature = "modules")]
pub(crate) use module::evaluate_module_values;

/// Evaluate a template against a context and registry, producing the final
/// string output.
///
/// This creates a fresh evaluator with an empty scope stack on each call.
/// For repeated evaluation of the same template, use [`CompiledTemplate`](crate::CompiledTemplate).
pub fn evaluate(
    template: &Template,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<String, EvalError> {
    Ok(evaluate_value(template, ctx, registry)?.to_output_string())
}

/// Evaluate a template and return its [`Value`].
///
/// A template's result is a value; the string produced by [`evaluate`] is
/// that value passed through [`Value::to_output_string`]. For a template
/// with no `{# return expr #}` the value is simply
/// [`Value::String`] holding the rendered output.
///
/// ```rust
/// use weaver_lang::{parse, evaluate_value, SimpleContext, Registry, Value};
///
/// let registry = Registry::new();
/// let mut ctx = SimpleContext::new();
///
/// // No return: the value is the rendered output.
/// let plain = parse("Hello").unwrap();
/// assert_eq!(
///     evaluate_value(&plain, &mut ctx, &registry).unwrap(),
///     Value::String("Hello".into()),
/// );
///
/// // A valued return replaces the output entirely.
/// let tags = parse(r#"ignored{# return ["sword", "cursed"] #}"#).unwrap();
/// assert_eq!(
///     evaluate_value(&tags, &mut ctx, &registry).unwrap(),
///     Value::Array(vec!["sword".into(), "cursed".into()]),
/// );
/// ```
pub fn evaluate_value(
    template: &Template,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<Value, EvalError> {
    let mut evaluator = Evaluator::new(EvalOptions::default());
    evaluator.eval_template_value(template, ctx, registry)
}

/// Evaluate a parsed expression and return its [`Value`] directly.
///
/// Unlike [`evaluate`], which walks a full template AST and produces
/// a string, this evaluates a single expression and returns the typed
/// result. The value is not coerced to a string — you get the actual
/// [`Value::Bool`], [`Value::Number`], etc.
///
/// This is the evaluation counterpart to [`parse_expr`](crate::parse_expr).
/// Together they support use cases like lorebook activation conditions
/// where you need a boolean result, not rendered text.
///
/// # Examples
///
/// ```rust
/// use weaver_lang::{parse_expr, eval_expr_value, SimpleContext, Registry, Value};
///
/// let expr = parse_expr("1 + 2 == 3").unwrap();
/// let mut ctx = SimpleContext::new();
/// let registry = Registry::new();
///
/// let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
/// assert_eq!(result, Value::Bool(true));
/// ```
///
/// ```rust
/// use weaver_lang::{parse_expr, eval_expr_value, SimpleContext, Registry, Value};
///
/// let expr = parse_expr(r#"{{global:hp}} > 50"#).unwrap();
/// let mut ctx = SimpleContext::new();
/// ctx.set("global", "hp", 75i64);
/// let registry = Registry::new();
///
/// let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
/// assert_eq!(result, Value::Bool(true));
/// ```
pub fn eval_expr_value(
    expr: &Expr,
    ctx: &mut impl EvalContext,
    registry: &Registry,
) -> Result<Value, EvalError> {
    let mut evaluator = Evaluator::new(EvalOptions::default());
    evaluator.eval_expr(expr, ctx, registry)
}

/// Evaluate a template with custom options for resource limits, cancellation,
/// and lenient mode.
///
/// # Example: resource limits
///
/// ```rust
/// use weaver_lang::{evaluate_with_options, EvalOptions, SimpleContext, Registry};
///
/// let template = weaver_lang::parse("Hello!").unwrap();
/// let mut ctx = SimpleContext::new();
/// let registry = Registry::new();
///
/// let opts = EvalOptions::new().max_node_evaluations(1000).max_iterations(100);
/// let result = evaluate_with_options(&template, &mut ctx, &registry, opts);
/// assert_eq!(result.unwrap(), "Hello!");
/// ```
///
/// # Example: lenient mode
///
/// ```rust
/// use weaver_lang::{evaluate_with_options, EvalOptions, SimpleContext, Registry};
///
/// let template = weaver_lang::parse("Hi {{global:missing}}!").unwrap();
/// let mut ctx = SimpleContext::new();
/// let registry = Registry::new();
///
/// // Strict mode (default) would error. Lenient mode passes through raw syntax.
/// let opts = EvalOptions::new().lenient(true);
/// let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
/// assert_eq!(result, "Hi {{global:missing}}!");
/// ```
pub fn evaluate_with_options(
    template: &Template,
    ctx: &mut impl EvalContext,
    registry: &Registry,
    options: EvalOptions,
) -> Result<String, EvalError> {
    Ok(evaluate_value_with_options(template, ctx, registry, options)?.to_output_string())
}

/// Evaluate a template with custom options and return its [`Value`].
///
/// The value counterpart to [`evaluate_with_options`]; see
/// [`evaluate_value`] for what the returned value means.
pub fn evaluate_value_with_options(
    template: &Template,
    ctx: &mut impl EvalContext,
    registry: &Registry,
    options: EvalOptions,
) -> Result<Value, EvalError> {
    let mut evaluator = Evaluator::new(options);
    evaluator.eval_template_value(template, ctx, registry)
}

// ── Evaluation options ──────────────────────────────────────────────────

/// Configuration for resource limits, cancellation, and error handling
/// during template evaluation.
///
/// Create with [`EvalOptions::new()`] and chain builder methods:
///
/// ```rust
/// use weaver_lang::EvalOptions;
/// use std::sync::Arc;
/// use std::sync::atomic::AtomicBool;
///
/// let token = Arc::new(AtomicBool::new(false));
/// let opts = EvalOptions::new()
///     .max_node_evaluations(10_000)
///     .max_iterations(1_000)
///     .cancellation_token(token)
///     .lenient(true);
/// ```
#[derive(Clone, Default)]
pub struct EvalOptions {
    /// Maximum number of AST node evaluations before the evaluator
    /// returns a [`ResourceLimit`](EvalErrorKind::ResourceLimit) error.
    /// `None` means unlimited.
    pub max_node_evaluations: Option<u64>,

    /// Maximum number of loop iterations (across all foreach blocks)
    /// before the evaluator returns a
    /// [`ResourceLimit`](EvalErrorKind::ResourceLimit) error.
    /// `None` means unlimited.
    pub max_iterations: Option<u64>,

    /// An external flag that can be set to `true` to cancel an
    /// in-progress evaluation. Checked after each node evaluation.
    pub cancellation_token: Option<Arc<AtomicBool>>,

    /// When `true`, undefined variables, failed processor/command calls,
    /// and trigger/document errors render as their original raw syntax
    /// instead of producing hard errors.
    ///
    /// Useful for preview/authoring contexts where partial results are
    /// preferred over failure.
    pub lenient: bool,
}

impl EvalOptions {
    /// Create a new `EvalOptions` with all defaults (no limits, strict mode).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the maximum number of AST node evaluations.
    pub fn max_node_evaluations(mut self, limit: u64) -> Self {
        self.max_node_evaluations = Some(limit);
        self
    }

    /// Set the maximum number of loop iterations.
    pub fn max_iterations(mut self, limit: u64) -> Self {
        self.max_iterations = Some(limit);
        self
    }

    /// Attach a cancellation token. Set the `AtomicBool` to `true` from
    /// another thread to abort evaluation.
    pub fn cancellation_token(mut self, token: Arc<AtomicBool>) -> Self {
        self.cancellation_token = Some(token);
        self
    }

    /// Enable or disable lenient evaluation mode.
    pub fn lenient(mut self, lenient: bool) -> Self {
        self.lenient = lenient;
        self
    }
}

impl std::fmt::Debug for EvalOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvalOptions")
            .field("max_node_evaluations", &self.max_node_evaluations)
            .field("max_iterations", &self.max_iterations)
            .field("cancellation_token", &self.cancellation_token.is_some())
            .field("lenient", &self.lenient)
            .finish()
    }
}

// ── Lexical scope stack ─────────────────────────────────────────────────

struct ScopeFrame {
    bindings: HashMap<String, Value>,
}

impl ScopeFrame {
    fn new() -> Self {
        Self {
            bindings: HashMap::new(),
        }
    }

    fn set(&mut self, name: String, value: Value) {
        self.bindings.insert(name, value);
    }

    fn get(&self, name: &str) -> Option<&Value> {
        self.bindings.get(name)
    }
}

/// A pending flow signal, set by a flow statement and consumed by the
/// construct that owns it.
///
/// This is deliberately a field on the evaluator rather than a variant on
/// [`EvalError`]. Lenient mode turns *any* `Err` from a command into
/// passthrough text (see `eval_node`), so a flow signal travelling as an
/// error would be silently swallowed and rendered into the output.
#[derive(Debug, Clone)]
enum Flow {
    /// Consumed by the innermost `foreach`.
    Break,
    /// Consumed by the innermost `foreach`.
    Continue,
    /// Never consumed by a loop. Returns the inner [`Value`].
    Return(Value),
    /// Similar to [`Flow::Return`], but returns the accumulated content so far.
    Stop,
}

struct Evaluator {
    scopes: Vec<ScopeFrame>,
    options: EvalOptions,
    node_count: u64,
    iteration_count: u64,
    /// Set by a flow statement, cleared by whatever handles it.
    flow: Option<Flow>,
    /// The bound `input` scope of a WTN document.
    ///
    /// `None` in text mode, where `input` is an ordinary host scope like
    /// any other. In WTN the evaluator owns it, so a declared default
    /// is applied in one place rather than by every host.
    inputs: Option<BTreeMap<String, Value>>,
    /// Module processors currently executing, to stop runaway recursion
    /// before it overflows the stack.
    #[cfg(feature = "modules")]
    call_depth: usize,
}

impl Evaluator {
    fn new(options: EvalOptions) -> Self {
        Self {
            scopes: Vec::new(),
            options,
            node_count: 0,
            iteration_count: 0,
            flow: None,
            inputs: None,
            #[cfg(feature = "modules")]
            call_depth: 0,
        }
    }

    /// Evaluate one expression outside any template, for WTN.
    #[cfg(feature = "inputs")]
    fn eval_doc_value(
        &mut self,
        expr: &Expr,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Value, EvalError> {
        self.check_limits()?;
        self.eval_expr(expr, ctx, registry)
    }

    /// Evaluate a template and resolve the flow state into a [`Value`].
    fn eval_template_value(
        &mut self,
        template: &Template,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Value, EvalError> {
        let output = self.eval_template(template, ctx, registry)?;
        Ok(match self.flow.take() {
            // This is an explicit return in the form of `{# return expr #}`
            // (or `{# return #}`)
            Some(Flow::Return(value)) => value,
            // `{# stop #}` and a template that simply ran to the end return
            // the rendered output (thus far)
            _ => Value::String(output),
        })
    }

    fn push_scope(&mut self) {
        self.scopes.push(ScopeFrame::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn bind(&mut self, name: String, value: Value) {
        if let Some(frame) = self.scopes.last_mut() {
            frame.set(name, value);
        }
    }

    fn resolve_lexical(&self, name: &str) -> Option<Value> {
        for frame in self.scopes.iter().rev() {
            if let Some(val) = frame.get(name) {
                return Some(val.clone());
            }
        }
        None
    }

    /// Check resource limits and cancellation. Called once per node evaluation.
    fn check_limits(&mut self) -> Result<(), EvalError> {
        self.node_count += 1;

        if let Some(max) = self.options.max_node_evaluations
            && self.node_count > max
        {
            return Err(EvalError::new(
                EvalErrorKind::ResourceLimit,
                format!("evaluation exceeded maximum of {max} node evaluations"),
            ));
        }

        if let Some(ref token) = self.options.cancellation_token
            && token.load(Ordering::Relaxed)
        {
            return Err(EvalError::new(
                EvalErrorKind::Cancelled,
                "evaluation cancelled",
            ));
        }

        Ok(())
    }

    /// Check iteration limit. Called once per foreach loop iteration.
    fn check_iteration_limit(&mut self) -> Result<(), EvalError> {
        self.iteration_count += 1;

        if let Some(max) = self.options.max_iterations
            && self.iteration_count > max
        {
            return Err(EvalError::new(
                EvalErrorKind::ResourceLimit,
                format!("evaluation exceeded maximum of {max} loop iterations"),
            ));
        }

        Ok(())
    }

    // ── Template evaluation ─────────────────────────────────────────────

    fn eval_template(
        &mut self,
        template: &Template,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<String, EvalError> {
        let mut output = String::new();
        let nodes = &template.nodes;
        let len = nodes.len();

        let mut i = 0;
        while i < len {
            // A flow statement anywhere in this template stops it here.
            if self.flow.is_some() {
                break;
            }

            match &nodes[i].node {
                NodeKind::Command(_)
                | NodeKind::Expression(_)
                | NodeKind::IfBlock(_)
                | NodeKind::ForEach(_) => {
                    // Check if this node is standalone on its line.
                    let info = check_standalone(&output, nodes, i);

                    // Standalone commands always consume their line (their
                    // return value is discarded). Everything else consumes
                    // its line only when it renders to nothing — empty or
                    // whitespace-only, e.g. a `none` variable, an empty
                    // document, or a block whose branch produced nothing.
                    // Anything that renders content keeps its line.
                    //
                    // Blocks take this same path rather than being resolved
                    // in the parser, because whether a block occupies a line
                    // of *output* depends on what its body rendered, which
                    // the parser cannot know.
                    let (consume_line, skip_newline) = if !info.is_standalone {
                        let fragment = self.eval_node(&nodes[i], ctx, registry)?;
                        output.push_str(&fragment);
                        (false, false)
                    } else if matches!(&nodes[i].node, NodeKind::Command(_)) {
                        // Evaluate the command (discard output)
                        self.eval_node(&nodes[i], ctx, registry)?;
                        (true, true)
                    } else {
                        let fragment = self.eval_node(&nodes[i], ctx, registry)?;
                        if fragment.trim().is_empty() {
                            (true, true)
                        } else {
                            // The indent before an opening tag belongs to
                            // that tag's line. A block body carries its own
                            // indentation, so keeping both would double it.
                            // An expression is the opposite: the indent is
                            // its rendered line's own and must stay.
                            let is_block = matches!(
                                &nodes[i].node,
                                NodeKind::IfBlock(_) | NodeKind::ForEach(_)
                            );
                            if is_block
                                && info.ws_only_trim > 0
                                && output.len() >= info.ws_only_trim
                            {
                                let new_len = output.len() - info.ws_only_trim;
                                output.truncate(new_len);
                            }

                            let supplies_newline = fragment.ends_with('\n');
                            output.push_str(&fragment);
                            (false, supplies_newline)
                        }
                    };

                    if consume_line {
                        // Trim trailing whitespace (indent) from output
                        if info.ws_only_trim > 0 && output.len() >= info.ws_only_trim {
                            let new_len = output.len() - info.ws_only_trim;
                            output.truncate(new_len);
                        }
                        // If at end of template, also trim the preceding newline
                        if info.trim_preceding_newline
                            && !output.is_empty()
                            && output.ends_with('\n')
                        {
                            output.pop();
                            // Handle \r\n
                            if output.ends_with('\r') {
                                output.pop();
                            }
                        }
                    }

                    if consume_line || skip_newline {
                        // Skip leading newline in the following literal
                        if i + 1 < len
                            && let NodeKind::Literal(text) = &nodes[i + 1].node
                        {
                            let trimmed = strip_leading_newline(text);
                            output.push_str(trimmed);
                            i += 2;
                            continue;
                        }

                        // If no following literal (node is at end), just skip
                        // past this node (already evaluated above).
                        i += 1;
                        continue;
                    }
                }
                _ => {
                    let fragment = self.eval_node(&nodes[i], ctx, registry)?;
                    output.push_str(&fragment);
                }
            }
            i += 1;
        }

        Ok(output)
    }

    fn eval_node(
        &mut self,
        node: &crate::ast::span::Spanned<NodeKind>,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<String, EvalError> {
        self.check_limits()?;

        match &node.node {
            NodeKind::Literal(text) => Ok(text.clone()),
            NodeKind::Expression(expr_kind) => {
                let value = self.eval_expr_kind(expr_kind, node.span, ctx, registry)?;
                Ok(value.to_output_string())
            }
            NodeKind::Command(cmd) => {
                let result = self.eval_command(cmd, node.span, ctx, registry);
                if self.options.lenient {
                    match result {
                        Ok(Some(v)) => Ok(v.to_output_string()),
                        Ok(None) => Ok(String::new()),
                        Err(_) => Ok(reconstruct_command(cmd)),
                    }
                } else {
                    match result? {
                        Some(v) => Ok(v.to_output_string()),
                        None => Ok(String::new()),
                    }
                }
            }
            NodeKind::IfBlock(block) => self.eval_if_block(block, ctx, registry),
            NodeKind::ForEach(block) => self.eval_foreach(block, ctx, registry),

            NodeKind::Break => {
                self.flow = Some(Flow::Break);
                Ok(String::new())
            }
            NodeKind::Stop => {
                self.flow = Some(Flow::Stop);
                Ok(String::new())
            }
            NodeKind::Continue => {
                self.flow = Some(Flow::Continue);
                Ok(String::new())
            }
            NodeKind::Return(value) => {
                let value = match value {
                    Some(expr) => self.eval_expr(expr, ctx, registry)?,
                    // Bare `{# return #}` is `{# return none #}`.
                    None => Value::None,
                };
                self.flow = Some(Flow::Return(value));
                Ok(String::new())
            }
        }
    }

    // ── Expression evaluation ───────────────────────────────────────────

    fn eval_expr(
        &mut self,
        expr: &Expr,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Value, EvalError> {
        self.eval_expr_kind(&expr.node, expr.span, ctx, registry)
    }

    fn eval_expr_kind(
        &mut self,
        kind: &ExprKind,
        span: crate::ast::span::Span,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Value, EvalError> {
        match kind {
            ExprKind::Literal(val) => Ok(val.clone()),

            ExprKind::ArrayLiteral(items) => {
                let mut values = Vec::with_capacity(items.len());
                self.collect_array_items(items, &mut values, ctx, registry)?;
                Ok(Value::Array(values))
            }

            ExprKind::ObjectLiteral(items) => {
                let mut map = BTreeMap::new();
                self.collect_object_items(items, &mut map, ctx, registry)?;
                Ok(Value::Object(map))
            }

            ExprKind::StringTemplate(template) => {
                Ok(Value::String(self.eval_template(template, ctx, registry)?))
            }

            ExprKind::Variant { name, values } => {
                let inner = match values.len() {
                    // A newtype variant carries its value directly; a tuple
                    // variant carries a list. Both are what serde reads back.
                    1 => self.eval_expr(&values[0], ctx, registry)?,
                    _ => {
                        let mut out = Vec::with_capacity(values.len());
                        for value in values {
                            out.push(self.eval_expr(value, ctx, registry)?);
                        }
                        Value::Array(out)
                    }
                };
                Ok(Value::Object(BTreeMap::from([(name.clone(), inner)])))
            }

            ExprKind::Variable(var) => self.resolve_variable(var, span, ctx),

            ExprKind::ProcessorCall(call) => {
                let args = self.eval_call_args(&call.args, ctx, registry)?;
                #[cfg(feature = "modules")]
                let result = match registry.module_processor(&call.namespace, &call.name) {
                    Some(f) => self.call_module_processor(f, &call.namespace, args, ctx, registry),
                    None => registry.call_processor(&call.namespace, &call.name, args),
                };
                #[cfg(not(feature = "modules"))]
                let result = registry.call_processor(&call.namespace, &call.name, args);
                let result = result.map_err(|e| {
                    if e.span.is_none() {
                        e.with_span(span)
                    } else {
                        e
                    }
                });

                if self.options.lenient {
                    result.or_else(|_| Ok(Value::String(reconstruct_processor(call))))
                } else {
                    result
                }
            }

            ExprKind::CommandCall(cmd) => {
                let result = self.eval_command(cmd, span, ctx, registry);

                if self.options.lenient {
                    result
                        .map(|v| v.unwrap_or(Value::None))
                        .or_else(|_| Ok(Value::String(reconstruct_command(cmd))))
                } else {
                    Ok(result?.unwrap_or(Value::None))
                }
            }

            ExprKind::Trigger(trig) => {
                let entry_id = self.eval_id_expr(&trig.entry_id, ctx, registry)?;
                let result = ctx.fire_trigger(&entry_id, registry).map_err(|e| {
                    if e.span.is_none() {
                        e.with_span(span)
                    } else {
                        e
                    }
                });

                if self.options.lenient {
                    result
                        .map(Value::String)
                        .or_else(|_| Ok(Value::String(reconstruct_trigger(&entry_id))))
                } else {
                    Ok(Value::String(result?))
                }
            }

            ExprKind::Document(doc) => {
                let document_id = self.eval_id_expr(&doc.document_id, ctx, registry)?;
                let result = ctx
                    .resolve_document_value(&document_id, registry)
                    .map_err(|e| {
                        if e.span.is_none() {
                            e.with_span(span)
                        } else {
                            e
                        }
                    });

                if self.options.lenient {
                    result.or_else(|_| Ok(Value::String(reconstruct_document(&document_id))))
                } else {
                    result
                }
            }

            ExprKind::BinaryOp { left, op, right } => {
                let left_val = self.eval_expr(left, ctx, registry)?;
                let right_val = self.eval_expr(right, ctx, registry)?;
                eval_binary_op(&left_val, *op, &right_val, span)
            }

            ExprKind::UnaryOp { op, operand } => {
                let val = self.eval_expr(operand, ctx, registry)?;
                eval_unary_op(*op, &val, span)
            }

            ExprKind::Index { base, index } => {
                let base_val = self.eval_expr(base, ctx, registry)?;
                let index_val = self.eval_expr(index, ctx, registry)?;
                self.eval_index(&base_val, &index_val, span)
            }
        }
    }

    /// Evaluate array items into the elements they produce.
    fn collect_array_items(
        &mut self,
        items: &[ArrayItem],
        out: &mut Vec<Value>,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<(), EvalError> {
        for item in items {
            self.check_limits()?;
            match item {
                ArrayItem::Element(expr) => out.push(self.eval_expr(expr, ctx, registry)?),
                ArrayItem::ForEach(loop_) => {
                    self.eval_value_foreach(loop_, ctx, registry, |ev, body, ctx, registry| {
                        ev.collect_array_items(body, out, ctx, registry)
                    })?;
                }
                ArrayItem::If(cond) => {
                    if let Some(body) = self.select_branch(cond, ctx, registry)? {
                        self.collect_array_items(body, out, ctx, registry)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluate object items into the entries they produce.
    ///
    /// A key must evaluate to a string, and a key produced twice is an
    /// error rather than a silent overwrite — the same rule the parser
    /// applies to keys it can see without evaluating.
    fn collect_object_items(
        &mut self,
        items: &[ObjectItem],
        out: &mut BTreeMap<String, Value>,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<(), EvalError> {
        for item in items {
            self.check_limits()?;
            match item {
                ObjectItem::Entry(entry) => {
                    let key = match self.eval_expr(&entry.key, ctx, registry)? {
                        Value::String(key) => key,
                        other => {
                            return Err(EvalError::type_error("string", other.type_name())
                                .with_span(entry.key.span));
                        }
                    };
                    let value = self.eval_expr(&entry.value, ctx, registry)?;
                    if out.insert(key.clone(), value).is_some() {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError,
                            format!("duplicate object key: {key}"),
                        )
                        .with_span(entry.key.span));
                    }
                }
                ObjectItem::ForEach(loop_) => {
                    self.eval_value_foreach(loop_, ctx, registry, |ev, body, ctx, registry| {
                        ev.collect_object_items(body, out, ctx, registry)
                    })?;
                }
                ObjectItem::If(cond) => {
                    if let Some(body) = self.select_branch(cond, ctx, registry)? {
                        self.collect_object_items(body, out, ctx, registry)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Run a loop in item position, binding and iterating exactly as the
    /// template-level `foreach` does — same scope discipline, same
    /// iteration limit.
    fn eval_value_foreach<T, C: EvalContext>(
        &mut self,
        loop_: &ValueForEach<T>,
        ctx: &mut C,
        registry: &Registry,
        mut body: impl FnMut(&mut Self, &[T], &mut C, &Registry) -> Result<(), EvalError>,
    ) -> Result<(), EvalError> {
        let iterable = self.eval_expr(&loop_.iterable, ctx, registry)?;
        let Value::Array(values) = iterable else {
            return Err(
                EvalError::not_iterable(iterable.type_name()).with_span(loop_.iterable.span)
            );
        };

        for value in values {
            self.check_iteration_limit()?;
            self.push_scope();
            self.bind(loop_.binding.clone(), value);
            let result = body(self, &loop_.body, ctx, registry);
            self.pop_scope();
            result?;
        }
        Ok(())
    }

    /// The branch of a conditional in item position whose body should run.
    fn select_branch<'a, T>(
        &mut self,
        cond: &'a ValueIf<T>,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Option<&'a [T]>, EvalError> {
        for (condition, body) in &cond.branches {
            if self.eval_expr(condition, ctx, registry)?.is_truthy() {
                return Ok(Some(body));
            }
        }
        Ok(cond.else_body.as_deref())
    }

    /// Index a value by a subscript computed at runtime.
    ///
    /// A string subscript reads an object key, a whole non-negative number
    /// reads an array position. Anything else is a type error rather than a
    /// coercion — `items["0"]` is a mistake worth hearing about.
    ///
    /// A subscript that lands nowhere is treated as absent, the same as a
    /// missing object key. Lenient mode cannot reconstruct a computed
    /// subscript the way it reconstructs a reference — the source form of
    /// `items[i]` depends on what `i` was — so it yields
    /// [`Value::None`] instead of passing text through.
    fn eval_index(
        &self,
        base: &Value,
        index: &Value,
        span: crate::ast::span::Span,
    ) -> Result<Value, EvalError> {
        let segment = match index {
            Value::String(key) => PathSegment::Key(key.clone()),
            Value::Number(n) => {
                if !n.is_finite() || n.fract() != 0.0 || *n < 0.0 {
                    return Err(EvalError::new(
                        EvalErrorKind::TypeError,
                        format!("index must be a whole, non-negative number, got {n}"),
                    )
                    .with_span(span));
                }
                PathSegment::Index(*n as usize)
            }
            other => {
                return Err(
                    EvalError::type_error("string or number", other.type_name()).with_span(span)
                );
            }
        };

        match base.get_segments(std::slice::from_ref(&segment)) {
            Ok(Some(val)) => Ok(val.clone()),
            Ok(None) if self.options.lenient => Ok(Value::None),
            Ok(None) => Err(EvalError::new(
                EvalErrorKind::UndefinedVariable,
                match &segment {
                    PathSegment::Key(key) => format!("no such key: {key}"),
                    PathSegment::Index(i) => {
                        format!(
                            "index {i} is out of range for an array of {}",
                            base.as_array().map_or(0, <[Value]>::len)
                        )
                    }
                },
            )
            .with_span(span)),
            Err(err) => {
                Err(EvalError::new(EvalErrorKind::TypeError, err.to_string()).with_span(span))
            }
        }
    }

    /// Evaluate a call's arguments, keeping each name as written.
    ///
    /// Matching them to what the callable expects is the registry's job —
    /// it is the only thing that can see the signature.
    fn eval_call_args(
        &mut self,
        args: &[CallArg],
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<CallArgs, EvalError> {
        let mut out = CallArgs::new();
        for arg in args {
            let value = self.eval_expr(&arg.value, ctx, registry)?;
            match &arg.name {
                Some(name) => out.named(name.clone(), value),
                None => out.positional(value),
            }
        }
        Ok(out)
    }

    /// Evaluate a trigger/document id expression and require it to be a
    /// string. A non-string id (e.g. `none`, a number, an array) is a type
    /// error rather than being silently coerced — this keeps the common
    /// `{{x}} != none` guard meaningful.
    fn eval_id_expr(
        &mut self,
        id: &Expr,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<String, EvalError> {
        let val = self.eval_expr(id, ctx, registry)?;
        match val {
            Value::String(s) => Ok(s),
            other => Err(EvalError::type_error("string", other.type_name()).with_span(id.span)),
        }
    }

    /// Evaluate a command call, forwarding context and registry.
    fn eval_command(
        &mut self,
        cmd: &CommandCall,
        span: crate::ast::span::Span,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<Option<Value>, EvalError> {
        let args = self.eval_call_args(&cmd.args, ctx, registry)?;
        registry.call_command(&cmd.name, args, ctx).map_err(|e| {
            if e.span.is_none() {
                e.with_span(span)
            } else {
                e
            }
        })
    }

    /// Variable resolution with lexical scope shadowing.
    ///
    /// - **Bare variables** (`{{item}}`): resolve from the lexical scope
    ///   stack only. These are loop bindings and never reach the host.
    /// - **`local` scope**: check lexical stack first, then EvalContext.
    /// - **All other scopes** (global, custom): go directly to EvalContext.
    ///
    /// This means a foreach binding `item` is accessible as `{{item}}`
    /// (preferred) or `{{local:item}}` (backward-compatible). Bare syntax
    /// does NOT fall through to the host context.
    ///
    /// Only the root name participates in any of this; a trailing dotted
    /// path is then indexed into whatever the root resolved to. A path that
    /// runs off the end of an object is reported exactly like a variable
    /// that does not exist — same error kind, same lenient passthrough.
    fn resolve_variable(
        &self,
        var: &VariableRef,
        span: crate::ast::span::Span,
        ctx: &impl EvalContext,
    ) -> Result<Value, EvalError> {
        match &var.scope {
            // Bare variable — lexical scope only
            None => match self.resolve_lexical(&var.name) {
                Some(root) => self.walk_path(&root, var, span),
                None => self.missing_variable(var, span),
            },
            // Scoped variable — check lexical for "local", then host
            Some(scope) => {
                if scope == "local"
                    && let Some(root) = self.resolve_lexical(&var.name)
                {
                    return self.walk_path(&root, var, span);
                }

                // In a WTN document the evaluator owns `input`, so a
                // declared default is not something the host has to know
                // about. In text mode `inputs` is None and this falls
                // through to the host like any other scope.
                if scope == "input"
                    && let Some(inputs) = &self.inputs
                {
                    return match inputs.get(&var.name) {
                        Some(root) => self.walk_path(root, var, span),
                        None => self.missing_variable(var, span),
                    };
                }

                // The host is only asked for the part of the path it could
                // plausibly resolve itself — named fields, up to the first
                // subscript. The rest is walked here, against whatever it
                // hands back.
                let host_path = var.host_path();
                let resolved = ctx
                    .resolve_variable_path(scope, &var.name, &host_path)
                    .map_err(|e| {
                        if e.span.is_none() {
                            e.with_span(span)
                        } else {
                            e
                        }
                    })?;

                match resolved {
                    Some(val) => self.walk_segments(&val, var.local_path(), var, span),
                    None => self.missing_variable(var, span),
                }
            }
        }
    }

    /// Index a reference's dotted path into an already-resolved root.
    ///
    /// Used for lexical bindings, where the evaluator holds the value
    /// itself. Host-resolved variables go through
    /// [`EvalContext::resolve_variable_path`] instead, which lets the host
    /// do the same walk its own way.
    fn walk_path(
        &self,
        root: &Value,
        var: &VariableRef,
        span: crate::ast::span::Span,
    ) -> Result<Value, EvalError> {
        self.walk_segments(root, &var.path, var, span)
    }

    /// Walk `path` into `root`, reporting a dead end as `var` going missing.
    ///
    /// `var` is carried only for diagnostics: it is the reference as
    /// written, which is what the reader needs to see, whether the walk
    /// started at the root or resumed after the host answered part of it.
    fn walk_segments(
        &self,
        root: &Value,
        path: &[PathSegment],
        var: &VariableRef,
        span: crate::ast::span::Span,
    ) -> Result<Value, EvalError> {
        match root.get_segments(path) {
            Ok(Some(val)) => Ok(val.clone()),
            Ok(None) => self.missing_variable(var, span),
            Err(err) => {
                Err(EvalError::new(EvalErrorKind::TypeError, err.to_string()).with_span(span))
            }
        }
    }

    /// A reference that did not resolve — either the name is unknown or the
    /// dotted path ran off the end of an object.
    ///
    /// Lenient mode passes the reference through in its source form so the
    /// output stays re-parseable; strict mode errors.
    fn missing_variable(
        &self,
        var: &VariableRef,
        span: crate::ast::span::Span,
    ) -> Result<Value, EvalError> {
        if self.options.lenient {
            return Ok(Value::String(var.to_source()));
        }
        let err = match &var.scope {
            Some(scope) => EvalError::undefined_variable(scope, &var.full_name()),
            None => EvalError::new(
                EvalErrorKind::UndefinedVariable,
                format!("undefined loop variable: {}", var.full_name()),
            ),
        };
        Err(err.with_span(span))
    }

    // ── Control flow ────────────────────────────────────────────────────

    fn eval_if_block(
        &mut self,
        block: &IfBlock,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<String, EvalError> {
        let cond_val = self.eval_expr(&block.condition, ctx, registry)?;
        if cond_val.is_truthy() {
            return self.eval_template(&block.body, ctx, registry);
        }

        for elif in &block.elif_branches {
            let elif_val = self.eval_expr(&elif.condition, ctx, registry)?;
            if elif_val.is_truthy() {
                return self.eval_template(&elif.body, ctx, registry);
            }
        }

        if let Some(else_body) = &block.else_body {
            return self.eval_template(else_body, ctx, registry);
        }

        Ok(String::new())
    }

    fn eval_foreach(
        &mut self,
        block: &ForEachBlock,
        ctx: &mut impl EvalContext,
        registry: &Registry,
    ) -> Result<String, EvalError> {
        let iterable = self.eval_expr(&block.iterable, ctx, registry)?;

        let type_name = iterable.type_name();
        let items = iterable
            .into_array()
            .ok_or_else(|| EvalError::not_iterable(type_name).with_span(block.iterable.span))?;

        let mut output = String::new();

        self.push_scope();

        for item in items {
            self.check_iteration_limit()?;
            self.bind(block.binding.clone(), item);
            let fragment = self.eval_template(&block.body, ctx, registry)?;
            output.push_str(&fragment);

            match self.flow {
                Some(Flow::Break) => {
                    self.flow = None;
                    break;
                }
                Some(Flow::Continue) => {
                    self.flow = None;
                }
                // Return and Stop belong to the template, not the loop:
                // leave them set so they propagate past every enclosing
                // block.
                Some(Flow::Return(_) | Flow::Stop) => break,
                None => {}
            }
        }

        // Reached on every path, including a propagating return — the
        // loop exits by `break`, never by an early `return` from here.
        self.pop_scope();

        Ok(output)
    }
}

// ── Lenient mode: raw syntax reconstruction ─────────────────────────────

fn reconstruct_processor(call: &ProcessorCall) -> String {
    format!(
        "@[{}.{}({})]",
        call.namespace,
        call.name,
        reconstruct_args(&call.args)
    )
}

/// Reproduce an argument list in the form it was written, so lenient
/// output stays re-parseable.
fn reconstruct_args(args: &[CallArg]) -> String {
    args.iter()
        .map(|arg| match &arg.name {
            Some(name) => format!("{name}: ..."),
            None => "...".to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn reconstruct_command(cmd: &CommandCall) -> String {
    format!("$[{}({})]", cmd.name, reconstruct_args(&cmd.args))
}

fn reconstruct_trigger(entry_id: &str) -> String {
    format!("<trigger id=\"{entry_id}\">")
}

fn reconstruct_document(document_id: &str) -> String {
    format!("[[{document_id}]]")
}

// ── Standalone command detection ────────────────────────────────────────

/// Result of standalone detection for a command node.
struct StandaloneInfo {
    /// Whether the command is standalone on its line.
    is_standalone: bool,
    /// Number of bytes of whitespace-only content to trim from the
    /// already-accumulated output (the indent before the command).
    /// Does NOT include the preceding newline.
    ws_only_trim: usize,
    /// Whether to also trim the preceding newline character.
    /// This is true only when there is no following literal (command at end).
    trim_preceding_newline: bool,
}

/// Check if the command or expression at `idx` is standalone on its line.
///
/// The preceding-context check is based on the rendered `output` so far
/// rather than the preceding AST literal: the AST alone cannot tell a
/// mid-line whitespace gap (`@[proc] $[cmd]`) apart from the line-start
/// residue left behind after earlier lines were consumed (stripped tag
/// lines, standalone commands). The output can — we are at a line start
/// exactly when the output is empty or ends with a newline followed only
/// by spaces/tabs.
fn check_standalone(output: &str, nodes: &[Node], idx: usize) -> StandaloneInfo {
    let not_standalone = StandaloneInfo {
        is_standalone: false,
        ws_only_trim: 0,
        trim_preceding_newline: false,
    };

    // Check preceding context: the rendered output so far must end at a
    // line boundary — empty, or \n followed only by spaces/tabs. The
    // trailing spaces/tabs are this line's indent (ws_only_trim).
    let at_start = idx == 0;
    let bytes = output.as_bytes();
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b' ' || bytes[end - 1] == b'\t') {
        end -= 1;
    }
    let preceding_ok = end == 0 || bytes[end - 1] == b'\n';
    let ws_after_nl = bytes.len() - end;

    if !preceding_ok {
        return not_standalone;
    }

    // Check following context: the next node must be a literal starting
    // with a newline, OR the command must be the last node.
    let has_following = idx + 1 < nodes.len();
    let following_ok = if !has_following {
        true
    } else {
        match &nodes[idx + 1].node {
            NodeKind::Literal(text) => text.starts_with('\n') || text.starts_with("\r\n"),
            _ => false,
        }
    };

    if !following_ok {
        return not_standalone;
    }

    // A command that is the only node (no preceding AND no following)
    // is NOT standalone — it should render its return value normally.
    if at_start && !has_following {
        return not_standalone;
    }

    if !following_ok {
        return not_standalone;
    }

    // Command at end of template (no following literal): trim the newline
    // AND whitespace from the preceding literal.
    // Command in middle: only trim whitespace indent, strip \n from following.
    let trim_preceding_newline = !has_following && idx > 0;

    StandaloneInfo {
        is_standalone: true,
        ws_only_trim: ws_after_nl,
        trim_preceding_newline,
    }
}

/// Strip the leading newline (\n or \r\n) from a string.
fn strip_leading_newline(s: &str) -> &str {
    if let Some(stripped) = s.strip_prefix("\r\n") {
        stripped
    } else if let Some(stripped) = s.strip_prefix('\n') {
        stripped
    } else {
        s
    }
}

// ── Pure operator evaluation ────────────────────────────────────────────

fn eval_binary_op(
    left: &Value,
    op: BinOp,
    right: &Value,
    span: crate::ast::span::Span,
) -> Result<Value, EvalError> {
    match op {
        BinOp::Eq => Ok(Value::Bool(values_equal(left, right))),
        BinOp::NotEq => Ok(Value::Bool(!values_equal(left, right))),
        BinOp::Lt | BinOp::Gt | BinOp::LtEq | BinOp::GtEq => {
            let l = require_number(left, span)?;
            let r = require_number(right, span)?;
            let result = match op {
                BinOp::Lt => l < r,
                BinOp::Gt => l > r,
                BinOp::LtEq => l <= r,
                BinOp::GtEq => l >= r,
                _ => unreachable!(),
            };
            Ok(Value::Bool(result))
        }
        BinOp::And => Ok(Value::Bool(left.is_truthy() && right.is_truthy())),
        BinOp::Or => Ok(Value::Bool(left.is_truthy() || right.is_truthy())),
        BinOp::Add => eval_add(left, right, span),
        BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
            let l = require_number(left, span)?;
            let r = require_number(right, span)?;
            let result = match op {
                BinOp::Sub => l - r,
                BinOp::Mul => l * r,
                BinOp::Div => {
                    if r == 0.0 {
                        return Err(EvalError::new(
                            EvalErrorKind::ArithmeticError,
                            "division by zero",
                        )
                        .with_span(span));
                    }
                    l / r
                }
                BinOp::Mod => {
                    if r == 0.0 {
                        return Err(EvalError::new(
                            EvalErrorKind::ArithmeticError,
                            "modulo by zero",
                        )
                        .with_span(span));
                    }
                    l % r
                }
                _ => unreachable!(),
            };
            Ok(Value::Number(result))
        }
    }
}

fn eval_add(left: &Value, right: &Value, span: crate::ast::span::Span) -> Result<Value, EvalError> {
    if let (Some(l), Some(r)) = (left.as_number(), right.as_number()) {
        return Ok(Value::Number(l + r));
    }
    if matches!(left, Value::String(_)) || matches!(right, Value::String(_)) {
        return Ok(Value::String(format!(
            "{}{}",
            left.to_output_string(),
            right.to_output_string()
        )));
    }
    Err(EvalError::type_error(
        "number or string",
        &format!("{} + {}", left.type_name(), right.type_name()),
    )
    .with_span(span))
}

fn eval_unary_op(
    op: UnaryOp,
    val: &Value,
    span: crate::ast::span::Span,
) -> Result<Value, EvalError> {
    match op {
        UnaryOp::Not => Ok(Value::Bool(!val.is_truthy())),
        UnaryOp::Neg => {
            let n = require_number(val, span)?;
            Ok(Value::Number(-n))
        }
    }
}

fn values_equal(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Number(a), Value::Number(b)) => (a - b).abs() < f64::EPSILON,
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::None, Value::None) => true,
        _ => false,
    }
}

fn require_number(val: &Value, span: crate::ast::span::Span) -> Result<f64, EvalError> {
    val.as_number()
        .ok_or_else(|| EvalError::type_error("number", val.type_name()).with_span(span))
}

// ── Tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser;
    use crate::registry::{ClosureCommand, ClosureProcessor};

    fn eval_simple(source: &str) -> String {
        let template = parser::parse(source).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        evaluate(&template, &mut ctx, &registry).expect("eval failed")
    }

    fn eval_with_ctx(source: &str, ctx: &mut SimpleContext) -> String {
        let template = parser::parse(source).expect("parse failed");
        let registry = Registry::new();
        evaluate(&template, ctx, &registry).expect("eval failed")
    }

    #[test]
    fn test_literal() {
        assert_eq!(eval_simple("Hello, world!"), "Hello, world!");
    }

    #[test]
    fn test_variable_substitution() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "name", "Alice");
        assert_eq!(
            eval_with_ctx("Hello, {{global:name}}!", &mut ctx),
            "Hello, Alice!"
        );
    }

    /// A character sheet: nested objects, an array, and a scalar leaf.
    fn alice() -> Value {
        Value::object([
            ("name", Value::String("Alice".to_string())),
            (
                "stats",
                Value::object([("hp", Value::Number(10.0)), ("mp", Value::Number(3.0))]),
            ),
            (
                "inventory",
                Value::Array(vec!["sword".into(), "shield".into()]),
            ),
        ])
    }

    #[test]
    fn test_dotted_path_indexes_into_object() {
        // The host is asked for the root only; the language walks the rest.
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        assert_eq!(eval_with_ctx("{{char:alice.name}}", &mut ctx), "Alice");
        assert_eq!(eval_with_ctx("{{char:alice.stats.hp}}", &mut ctx), "10");
    }

    #[test]
    fn test_path_to_array_keeps_join_rendering() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        assert_eq!(
            eval_with_ctx("{{char:alice.inventory}}", &mut ctx),
            "sword, shield"
        );
    }

    #[test]
    fn test_object_renders_as_compact_json() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        assert_eq!(
            eval_with_ctx("{{char:alice.stats}}", &mut ctx),
            r#"{"hp":10,"mp":3}"#
        );
    }

    #[test]
    fn test_missing_path_segment_is_undefined_variable() {
        // Mirrors a missing variable exactly: same kind, full dotted name.
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        let template = parser::parse("{{char:alice.stats.luck}}").unwrap();
        let registry = Registry::new();
        let err = evaluate(&template, &mut ctx, &registry).unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::UndefinedVariable);
        assert!(err.message.contains("alice.stats.luck"), "{}", err.message);
    }

    #[test]
    fn test_indexing_a_non_object_is_a_type_error() {
        // Distinct from "absent": hp exists, it just cannot be indexed.
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        let template = parser::parse("{{char:alice.stats.hp.max}}").unwrap();
        let registry = Registry::new();
        let err = evaluate(&template, &mut ctx, &registry).unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::TypeError);
        assert!(err.span.is_some(), "type error should carry a span");
    }

    #[test]
    fn test_object_truthiness() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        ctx.set(
            "char",
            "empty",
            Value::object(Vec::<(String, Value)>::new()),
        );
        assert_eq!(
            eval_with_ctx("{# if {{char:alice.stats}} #}yes{# endif #}", &mut ctx),
            "yes"
        );
        assert_eq!(
            eval_with_ctx(
                "{# if {{char:empty}} #}yes{# else #}no{# endif #}",
                &mut ctx
            ),
            "no"
        );
    }

    #[test]
    fn test_bare_variable_path_in_foreach() {
        // The reason bare vars needed paths: arrays of objects.
        let mut ctx = SimpleContext::new();
        ctx.set(
            "realm",
            "npcs",
            Value::Array(vec![
                Value::object([("name", "Alice")]),
                Value::object([("name", "Bob")]),
            ]),
        );
        assert_eq!(
            eval_with_ctx(
                "{# foreach npc in {{realm:npcs}} #}{{npc.name}} {# endforeach #}",
                &mut ctx
            ),
            "Alice Bob "
        );
    }

    #[test]
    fn test_local_scope_path_matches_bare_path() {
        let mut ctx = SimpleContext::new();
        ctx.set(
            "realm",
            "npcs",
            Value::Array(vec![Value::object([("name", "Alice")])]),
        );
        assert_eq!(
            eval_with_ctx(
                "{# foreach npc in {{realm:npcs}} #}{{local:npc.name}}{# endforeach #}",
                &mut ctx
            ),
            "Alice"
        );
    }

    #[test]
    fn test_dotted_path_lenient_reconstruction() {
        let template = parser::parse("{{char:alice.inventory}}").unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let opts = EvalOptions::new().lenient(true);
        let out = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(out, "{{char:alice.inventory}}");
    }

    #[test]
    fn test_lenient_reconstruction_for_missing_segment() {
        // The root resolves but the path does not — lenient mode still has
        // to emit the whole reference, not the part it managed to reach.
        let template = parser::parse("{{char:alice.stats.luck}}").unwrap();
        let mut ctx = SimpleContext::new();
        ctx.set("char", "alice", alice());
        let registry = Registry::new();
        let opts = EvalOptions::new().lenient(true);
        let out = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(out, "{{char:alice.stats.luck}}");
    }

    #[test]
    fn test_lenient_reconstruction_for_bare_path() {
        let template = parser::parse("{{npc.name}}").unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let opts = EvalOptions::new().lenient(true);
        let out = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(out, "{{npc.name}}");
    }

    #[test]
    fn test_if_true() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        assert_eq!(
            eval_with_ctx("{# if {{global:show}} #}yes{# endif #}", &mut ctx),
            "yes"
        );
    }

    #[test]
    fn test_if_false_with_else() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(false));
        assert_eq!(
            eval_with_ctx(
                "{# if {{global:show}} #}yes{# else #}no{# endif #}",
                &mut ctx
            ),
            "no"
        );
    }

    #[test]
    fn test_elif() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "x", Value::Number(2.0));
        assert_eq!(
            eval_with_ctx(
                "{# if {{global:x}} == 1 #}one{# elif {{global:x}} == 2 #}two{# else #}other{# endif #}",
                &mut ctx
            ),
            "two"
        );
    }

    #[test]
    fn test_foreach() {
        assert_eq!(
            eval_simple(r#"{# foreach item in ["a", "b", "c"] #}{{item}}{# endforeach #}"#),
            "abc"
        );
    }

    #[test]
    fn test_foreach_with_separator() {
        assert_eq!(
            eval_simple(r#"{# foreach item in ["a", "b", "c"] #}{{item}}, {# endforeach #}"#),
            "a, b, c, "
        );
    }

    #[test]
    fn test_processor_call() {
        let template = parser::parse(r#"@[math.add(a: 1, b: 2)]"#).expect("parse failed");
        let mut ctx = SimpleContext::new();

        let mut registry = Registry::new();
        registry.register_processor(ClosureProcessor::new("math", "add", |props| {
            let a = props.get("a").and_then(|v| v.as_number()).unwrap_or(0.0);
            let b = props.get("b").and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Value::Number(a + b))
        }));

        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "3");
    }

    #[test]
    fn test_command_call() {
        let template = parser::parse(r#"$[greet("world")]"#).expect("parse failed");
        let mut ctx = SimpleContext::new();

        let mut registry = Registry::new();
        registry.register_command(ClosureCommand::new("greet", |args| {
            let name = args.first().and_then(|v| v.as_string()).unwrap_or("anon");
            Ok(Some(Value::String(format!("Hello, {name}!"))))
        }));

        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Hello, world!");
    }

    #[test]
    fn test_arithmetic_operators() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "a", Value::Number(10.0));
        ctx.set("global", "b", Value::Number(3.0));

        // Arithmetic is tested via if conditions — weaver-lang doesn't have
        // a standalone expression-in-template syntax beyond variables/calls.
        assert_eq!(
            eval_with_ctx(
                r#"{# if {{global:a}} + {{global:b}} == 13 #}correct{# else #}wrong{# endif #}"#,
                &mut ctx
            ),
            "correct"
        );
    }

    #[test]
    fn test_undefined_variable_errors() {
        let template = parser::parse("{{global:missing}}").expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry);
        assert!(result.is_err());
    }

    #[test]
    fn test_foreach_does_not_shadow_global() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "item", "GLOBAL_VALUE");
        let src = r#"{# foreach item in ["local_val"] #}local={{item}} global={{global:item}}{# endforeach #}"#;
        assert_eq!(
            eval_with_ctx(src, &mut ctx),
            "local=local_val global=GLOBAL_VALUE"
        );
    }

    #[test]
    fn test_foreach_shadows_host_local() {
        let mut ctx = SimpleContext::new();
        ctx.set("local", "item", "HOST_VALUE");
        let src = r#"before={{local:item}} {# foreach item in ["LOOP"] #}during={{item}}{# endforeach #} after={{local:item}}"#;
        assert_eq!(
            eval_with_ctx(src, &mut ctx),
            "before=HOST_VALUE during=LOOP after=HOST_VALUE"
        );
    }

    #[test]
    fn test_foreach_bare_and_local_scope_compat() {
        // Both {{item}} and {{local:item}} resolve the loop binding
        assert_eq!(
            eval_simple(
                r#"{# foreach x in ["ok"] #}bare={{x}} scoped={{local:x}}{# endforeach #}"#
            ),
            "bare=ok scoped=ok"
        );
    }

    #[test]
    fn test_bare_variable_outside_loop_errors() {
        let template = parser::parse("{{oops}}").expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::UndefinedVariable);
        assert!(err.message.contains("oops"));
    }

    #[test]
    fn test_bare_variable_does_not_resolve_host_locals() {
        // A bare variable should NOT fall through to the host context
        let template = parser::parse("{{name}}").expect("parse failed");
        let mut ctx = SimpleContext::new();
        ctx.set("local", "name", "Alice");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry);
        assert!(
            result.is_err(),
            "bare {{name}} should not resolve host local:name"
        );
    }
}

#[cfg(test)]
mod whitespace_normalization_tests {
    use super::*;
    use crate::parser;
    use crate::registry::ClosureProcessor;

    #[test]
    fn test_if_block_standalone_no_extra_newlines() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        let src = "Line 1\n{# if {{global:show}} #}\nvisible\n{# endif #}\nLine 3";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Line 1\nvisible\nLine 3");
    }

    #[test]
    fn test_if_else_standalone() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(false));
        let src = "Before\n{# if {{global:show}} #}\nyes\n{# else #}\nno\n{# endif #}\nAfter";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Before\nno\nAfter");
    }

    #[test]
    fn test_if_elif_standalone() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "x", Value::Number(2.0));
        let src = "Before\n{# if {{global:x}} == 1 #}\none\n{# elif {{global:x}} == 2 #}\ntwo\n{# else #}\nother\n{# endif #}\nAfter";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Before\ntwo\nAfter");
    }

    #[test]
    fn test_foreach_standalone_no_extra_newlines() {
        let src = "Before\n{# foreach item in [\"a\", \"b\", \"c\"] #}\n- {{item}}\n{# endforeach #}\nAfter";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Before\n- a\n- b\n- c\nAfter");
    }

    #[test]
    fn test_if_at_start() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        let src = "{# if {{global:show}} #}\ncontent\n{# endif #}\nAfter";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "content\nAfter");
    }

    #[test]
    fn test_if_at_end() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        let src = "Before\n{# if {{global:show}} #}\ncontent\n{# endif #}";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Before\ncontent\n");
    }

    #[test]
    fn test_inline_if_not_affected() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        let src = "Result: {# if {{global:show}} #}yes{# endif #}!";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Result: yes!");
    }

    #[test]
    fn test_blank_line_preserved_between_blocks() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "show", Value::Bool(true));
        let src = "{# if {{global:show}} #}\ncontent\n{# endif #}\n\nMore text";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "content\n\nMore text");
    }

    #[test]
    fn test_foreach_with_indent() {
        let src = "Items:\n{# foreach item in [\"sword\", \"shield\"] #}\n  - {{item}}\n{# endforeach #}\nDone";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "Items:\n  - sword\n  - shield\nDone");
    }

    #[test]
    fn test_nested_if_in_foreach() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "flag", Value::Bool(true));
        let src = "{# foreach item in [\"a\", \"b\"] #}\n{# if {{global:flag}} #}\n{{item}}!\n{# endif #}\n{# endforeach #}";
        let template = parser::parse(src).expect("parse failed");
        let registry = Registry::new();
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(result, "a!\nb!\n");
    }

    #[test]
    fn test_full_scenario() {
        // Simulates the user's actual template (simplified)
        let mut ctx = SimpleContext::new();
        ctx.set("global", "class", "Mage");
        ctx.set("global", "name", "Traveler");
        ctx.set("global", "hp", Value::Number(100.0));

        let mut registry = Registry::new();
        registry.register_processor(ClosureProcessor::new("math", "mul", |props| {
            let a = props.get("a").and_then(|v| v.as_number()).unwrap_or(0.0);
            let b = props.get("b").and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Value::Number(a * b))
        }));

        // A set_var command
        use crate::registry::WeaverCommand;
        struct SetVarCmd;
        impl WeaverCommand for SetVarCmd {
            fn call(
                &self,
                args: Vec<Value>,
                ctx: &mut dyn EvalContext,
                _registry: &Registry,
            ) -> Result<Option<Value>, EvalError> {
                let key = args
                    .get(0)
                    .and_then(|v| v.as_string())
                    .unwrap_or("")
                    .to_string();
                let val = args.get(1).cloned().unwrap_or(Value::None);
                if let Some(pos) = key.find(':') {
                    ctx.set_variable(&key[..pos], &key[pos + 1..], val)?;
                }
                Ok(None)
            }
            fn signature(&self) -> crate::registry::CommandSignature {
                crate::registry::CommandSignature {
                    name: "set_var".to_string(),
                    description: "Set a variable.".to_string(),
                    returns: crate::registry::ValueType::None,
                    params: Vec::new(),
                    mutates_context: true,
                }
            }
        }
        registry.register_command(SetVarCmd);

        let src = "\
{# if {{global:class}} == \"Mage\" #}
The mage known as {{global:name}} channels arcane energy.
Their power level: @[math.mul(a: {{global:hp}}, b: 1.5)]
$[set_var(\"local:title\", \"Archmage\")]
Title bestowed: {{local:title}}
{# else #}
{{global:name}} wanders the realm, class unknown.
{# endif #}
$[set_var(\"local:power\", @[math.mul(a: {{global:hp}}, b: 1.5)])]
{# if {{local:power}} > 100 #}
$[set_var(\"local:title\", \"Test\")]
Epic test title: {{local:title}}
{# endif #}";

        let template = parser::parse(src).expect("parse failed");
        let result = evaluate(&template, &mut ctx, &registry).unwrap();
        assert_eq!(
            result,
            "The mage known as Traveler channels arcane energy.\nTheir power level: 150\nTitle bestowed: Archmage\nEpic test title: Test\n"
        );
    }
}

// ── Resource limits and options tests ───────────────────────────────────

#[cfg(test)]
mod options_tests {
    use super::*;
    use crate::parser;

    #[test]
    fn test_node_evaluation_limit() {
        // A simple template that exceeds a very low limit
        let src = r#"{# foreach item in ["a", "b", "c", "d", "e"] #}{{item}}{# endforeach #}"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        // Limit to 3 node evaluations — should fail
        let opts = EvalOptions::new().max_node_evaluations(3);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::ResourceLimit);
        assert!(err.message.contains("node evaluations"));
    }

    #[test]
    fn test_node_evaluation_limit_sufficient() {
        let src = "Hello, world!";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().max_node_evaluations(100);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Hello, world!");
    }

    #[test]
    fn test_iteration_limit() {
        let src = r#"{# foreach item in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"] #}{{item}}{# endforeach #}"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        // Allow only 5 iterations
        let opts = EvalOptions::new().max_iterations(5);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::ResourceLimit);
        assert!(err.message.contains("loop iterations"));
    }

    #[test]
    fn test_iteration_limit_sufficient() {
        let src = r#"{# foreach item in ["a", "b", "c"] #}{{item}}{# endforeach #}"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().max_iterations(100);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "abc");
    }

    #[test]
    fn test_cancellation() {
        let src = r#"{# foreach item in ["a", "b", "c"] #}{{item}}{# endforeach #}"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        // Pre-cancelled token
        let token = Arc::new(AtomicBool::new(true));
        let opts = EvalOptions::new().cancellation_token(token);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert_eq!(err.kind, EvalErrorKind::Cancelled);
    }

    #[test]
    fn test_cancellation_not_triggered() {
        let src = "Hello!";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let token = Arc::new(AtomicBool::new(false));
        let opts = EvalOptions::new().cancellation_token(token);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Hello!");
    }

    #[test]
    fn test_lenient_undefined_variable() {
        let src = "Hello, {{global:missing}}!";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Hello, {{global:missing}}!");
    }

    #[test]
    fn test_lenient_undefined_bare_variable() {
        let src = "Hello, {{missing}}!";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Hello, {{missing}}!");
    }

    #[test]
    fn test_lenient_defined_variable_still_resolves() {
        let src = "Hello, {{global:name}}!";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        ctx.set("global", "name", "Alice");
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Hello, Alice!");
    }

    #[test]
    fn test_lenient_undefined_processor() {
        let src = r#"Result: @[missing.proc(key: "val")]"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        // Should contain the reconstructed processor call
        assert!(result.starts_with("Result: @[missing.proc("));
    }

    #[test]
    fn test_lenient_undefined_command() {
        let src = r#"Result: $[unknown("arg")]"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert!(result.contains("$[unknown("));
    }

    #[test]
    fn test_lenient_trigger_fallback() {
        let src = r#"<trigger id="missing_entry">"#;
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, r#"<trigger id="missing_entry">"#);
    }

    #[test]
    fn test_lenient_document_fallback() {
        let src = "[[MISSING_DOC]]";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "[[MISSING_DOC]]");
    }

    #[test]
    fn test_lenient_mixed_defined_and_undefined() {
        let src = "Name: {{global:name}}, Score: {{global:score}}";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        ctx.set("global", "name", "Alice");
        // score is NOT set
        let registry = Registry::new();

        let opts = EvalOptions::new().lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "Name: Alice, Score: {{global:score}}");
    }

    #[test]
    fn test_strict_mode_is_default() {
        let src = "{{global:missing}}";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        // Default evaluate should still be strict
        let result = evaluate(&template, &mut ctx, &registry);
        assert!(result.is_err());
    }

    #[test]
    fn test_combined_limits_and_lenient() {
        let src = "{{global:missing}} and more";
        let template = parser::parse(src).expect("parse failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let opts = EvalOptions::new()
            .max_node_evaluations(1000)
            .max_iterations(100)
            .lenient(true);
        let result = evaluate_with_options(&template, &mut ctx, &registry, opts).unwrap();
        assert_eq!(result, "{{global:missing}} and more");
    }

    #[test]
    fn test_error_chaining() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let eval_err = EvalError::host_error("failed to load").with_source(io_err);
        assert_eq!(eval_err.kind, EvalErrorKind::HostError);
        assert!(eval_err.source.is_some());

        // Verify the error chain works via std::error::Error::source()
        let source = std::error::Error::source(&eval_err);
        assert!(source.is_some());
    }

    #[test]
    fn test_error_cloneable_with_source() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file not found");
        let eval_err = EvalError::host_error("failed to load").with_source(io_err);

        // EvalError should remain Clone even with a source
        let cloned = eval_err.clone();
        assert_eq!(cloned.message, eval_err.message);
        assert!(cloned.source.is_some());
    }
}

#[cfg(test)]
mod expr_eval_tests {
    use super::*;
    use crate::parser;
    use crate::registry::ClosureProcessor;

    fn eval_expr(source: &str) -> Value {
        let expr = parser::parse_expr(source).expect("parse_expr failed");
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        eval_expr_value(&expr, &mut ctx, &registry).expect("eval failed")
    }

    fn eval_expr_ctx(source: &str, ctx: &mut SimpleContext, registry: &Registry) -> Value {
        let expr = parser::parse_expr(source).expect("parse_expr failed");
        eval_expr_value(&expr, ctx, registry).expect("eval failed")
    }

    // ── Literals ────────────────────────────────────────────────────

    #[test]
    fn test_expr_string_literal() {
        assert_eq!(eval_expr(r#""hello""#), Value::String("hello".into()));
    }

    #[test]
    fn test_expr_number_literal() {
        assert_eq!(eval_expr("42"), Value::Number(42.0));
    }

    #[test]
    fn test_expr_float_literal() {
        assert_eq!(eval_expr("3.14"), Value::Number(3.14));
    }

    #[test]
    fn test_expr_negative_number() {
        assert_eq!(eval_expr("-7"), Value::Number(-7.0));
    }

    #[test]
    fn test_expr_bool_true() {
        assert_eq!(eval_expr("true"), Value::Bool(true));
    }

    #[test]
    fn test_expr_bool_false() {
        assert_eq!(eval_expr("false"), Value::Bool(false));
    }

    #[test]
    fn test_expr_none() {
        assert_eq!(eval_expr("none"), Value::None);
    }

    // ── Arrays ──────────────────────────────────────────────────────

    #[test]
    fn test_expr_empty_array() {
        assert_eq!(eval_expr("[]"), Value::Array(vec![]));
    }

    #[test]
    fn test_expr_array_of_strings() {
        assert_eq!(
            eval_expr(r#"["a", "b", "c"]"#),
            Value::Array(vec![
                Value::String("a".into()),
                Value::String("b".into()),
                Value::String("c".into()),
            ])
        );
    }

    #[test]
    fn test_expr_mixed_array() {
        assert_eq!(
            eval_expr(r#"["hello", 42, true]"#),
            Value::Array(vec![
                Value::String("hello".into()),
                Value::Number(42.0),
                Value::Bool(true),
            ])
        );
    }

    // ── Arithmetic ──────────────────────────────────────────────────

    #[test]
    fn test_expr_addition() {
        assert_eq!(eval_expr("1 + 2"), Value::Number(3.0));
    }

    #[test]
    fn test_expr_subtraction() {
        assert_eq!(eval_expr("10 - 3"), Value::Number(7.0));
    }

    #[test]
    fn test_expr_multiplication() {
        assert_eq!(eval_expr("4 * 5"), Value::Number(20.0));
    }

    #[test]
    fn test_expr_division() {
        assert_eq!(eval_expr("15 / 3"), Value::Number(5.0));
    }

    #[test]
    fn test_expr_chained_arithmetic() {
        // Left-to-right: 1 + (2 * 3) = 7
        assert_eq!(eval_expr("1 + 2 * 3"), Value::Number(7.0));
    }

    #[test]
    fn test_expr_parenthesized() {
        assert_eq!(eval_expr("(1 + 2) * 3"), Value::Number(9.0));
    }

    #[test]
    fn test_expr_modulo() {
        assert_eq!(eval_expr("5 % 2"), Value::Number(1.0));
    }

    #[test]
    fn test_expr_modulo_mul_chain() {
        assert_eq!(eval_expr("(11 % 3) * 2"), Value::Number(4.0));
    }

    #[test]
    fn test_expr_string_concatenation() {
        assert_eq!(
            eval_expr(r#""hello" + " " + "world""#),
            Value::String("hello world".into())
        );
    }

    // ── Comparison ──────────────────────────────────────────────────

    #[test]
    fn test_expr_eq_true() {
        assert_eq!(eval_expr("5 == 5"), Value::Bool(true));
    }

    #[test]
    fn test_expr_eq_false() {
        assert_eq!(eval_expr("5 == 6"), Value::Bool(false));
    }

    #[test]
    fn test_expr_neq() {
        assert_eq!(eval_expr("5 != 6"), Value::Bool(true));
    }

    #[test]
    fn test_expr_string_equality() {
        assert_eq!(eval_expr(r#""abc" == "abc""#), Value::Bool(true));
        assert_eq!(eval_expr(r#""abc" == "xyz""#), Value::Bool(false));
    }

    #[test]
    fn test_expr_lt() {
        assert_eq!(eval_expr("3 < 5"), Value::Bool(true));
        assert_eq!(eval_expr("5 < 3"), Value::Bool(false));
    }

    #[test]
    fn test_expr_gt() {
        assert_eq!(eval_expr("5 > 3"), Value::Bool(true));
    }

    #[test]
    fn test_expr_lteq() {
        assert_eq!(eval_expr("5 <= 5"), Value::Bool(true));
        assert_eq!(eval_expr("5 <= 6"), Value::Bool(true));
        assert_eq!(eval_expr("6 <= 5"), Value::Bool(false));
    }

    #[test]
    fn test_expr_gteq() {
        assert_eq!(eval_expr("5 >= 5"), Value::Bool(true));
        assert_eq!(eval_expr("5 >= 4"), Value::Bool(true));
        assert_eq!(eval_expr("4 >= 5"), Value::Bool(false));
    }

    // ── Logical operators ───────────────────────────────────────────

    #[test]
    fn test_expr_and() {
        assert_eq!(eval_expr("true && true"), Value::Bool(true));
        assert_eq!(eval_expr("true && false"), Value::Bool(false));
    }

    #[test]
    fn test_expr_or() {
        assert_eq!(eval_expr("false || true"), Value::Bool(true));
        assert_eq!(eval_expr("false || false"), Value::Bool(false));
    }

    #[test]
    fn test_expr_not() {
        assert_eq!(eval_expr("!true"), Value::Bool(false));
        assert_eq!(eval_expr("!false"), Value::Bool(true));
    }

    #[test]
    fn test_expr_not_truthy() {
        // 0 is falsy, non-zero is truthy
        assert_eq!(eval_expr("!0"), Value::Bool(true));
        assert_eq!(eval_expr("!1"), Value::Bool(false));
        // empty string is falsy
        assert_eq!(eval_expr(r#"!"""#), Value::Bool(true));
        assert_eq!(eval_expr(r#"!"hello""#), Value::Bool(false));
    }

    // ── Variables ───────────────────────────────────────────────────

    #[test]
    fn test_expr_scoped_variable() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "hp", 75i64);
        let registry = Registry::new();
        assert_eq!(
            eval_expr_ctx("{{state:hp}}", &mut ctx, &registry),
            Value::Number(75.0)
        );
    }

    #[test]
    fn test_expr_variable_in_comparison() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "level", 8i64);
        let registry = Registry::new();
        assert_eq!(
            eval_expr_ctx("{{state:level}} >= 5", &mut ctx, &registry),
            Value::Bool(true)
        );
    }

    #[test]
    fn test_expr_string_variable_equality() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "location", "dark_forest");
        let registry = Registry::new();
        assert_eq!(
            eval_expr_ctx(
                r#"{{state:location}} == "dark_forest""#,
                &mut ctx,
                &registry,
            ),
            Value::Bool(true)
        );
    }

    #[test]
    fn test_expr_variable_arithmetic() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "base_hp", 50i64);
        ctx.set("char", "level", 10i64);
        let registry = Registry::new();
        assert_eq!(
            eval_expr_ctx("{{char:base_hp}} + {{char:level}} * 5", &mut ctx, &registry,),
            // Precedence-climbing: 50 + (10 * 5) = 100
            Value::Number(100.0)
        );
    }

    #[test]
    fn test_expr_multiple_variables_logical() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "has_key", Value::Bool(true));
        ctx.set("state", "door_locked", Value::Bool(true));
        let registry = Registry::new();
        assert_eq!(
            eval_expr_ctx(
                "{{state:has_key}} && {{state:door_locked}}",
                &mut ctx,
                &registry,
            ),
            Value::Bool(true)
        );
    }

    // ── Processor calls ─────────────────────────────────────────────

    #[test]
    fn test_expr_processor_call() {
        let mut ctx = SimpleContext::new();
        let mut registry = Registry::new();
        registry.register_processor(ClosureProcessor::new("math", "add", |props| {
            let a = props.get("a").and_then(|v| v.as_number()).unwrap_or(0.0);
            let b = props.get("b").and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Value::Number(a + b))
        }));

        assert_eq!(
            eval_expr_ctx("@[math.add(a: 10, b: 20)]", &mut ctx, &registry),
            Value::Number(30.0)
        );
    }

    #[test]
    fn test_expr_processor_in_comparison() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "level", 10i64);
        let mut registry = Registry::new();
        registry.register_processor(ClosureProcessor::new("math", "mul", |props| {
            let a = props.get("a").and_then(|v| v.as_number()).unwrap_or(0.0);
            let b = props.get("b").and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Value::Number(a * b))
        }));

        assert_eq!(
            eval_expr_ctx(
                "@[math.mul(a: {{char:level}}, b: 1.5)] > 10",
                &mut ctx,
                &registry,
            ),
            Value::Bool(true) // 10 * 1.5 = 15 > 10
        );
    }

    #[test]
    fn test_expr_array_contains_processor() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "location", "dark_forest");
        let mut registry = Registry::new();
        registry.register_processor(ClosureProcessor::new("array", "contains", |props| {
            let items = props.get("items").and_then(|v| v.as_array()).unwrap_or(&[]);
            let value = props.get("value").cloned().unwrap_or(Value::None);
            let found = items.iter().any(|item| item == &value);
            Ok(Value::Bool(found))
        }));

        assert_eq!(
            eval_expr_ctx(
                r#"@[array.contains(items: ["dark_forest", "dark_forest_outskirts"], value: {{state:location}})]"#,
                &mut ctx,
                &registry,
            ),
            Value::Bool(true)
        );

        ctx.set("state", "location", "town_square");
        assert_eq!(
            eval_expr_ctx(
                r#"@[array.contains(items: ["dark_forest", "dark_forest_outskirts"], value: {{state:location}})]"#,
                &mut ctx,
                &registry,
            ),
            Value::Bool(false)
        );
    }

    // ── Error cases ─────────────────────────────────────────────────

    #[test]
    fn test_expr_undefined_variable_errors() {
        let expr = parser::parse_expr("{{state:missing}}").unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = eval_expr_value(&expr, &mut ctx, &registry);
        assert!(result.is_err());
    }

    #[test]
    fn test_expr_type_error_on_comparison() {
        // Comparing string < number should fail
        let expr = parser::parse_expr(r#""hello" < 5"#).unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = eval_expr_value(&expr, &mut ctx, &registry);
        assert!(result.is_err());
    }

    #[test]
    fn test_expr_division_by_zero() {
        let expr = parser::parse_expr("10 / 0").unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();
        let result = eval_expr_value(&expr, &mut ctx, &registry);
        assert!(result.is_err());
    }

    #[test]
    fn test_expr_parse_error_on_garbage() {
        let result = parser::parse_expr("== == ==");
        assert!(result.is_err());
    }

    // ── Activation-style conditions ─────────────────────────────────
    // These mirror the patterns that lorebook entries will actually use.

    #[test]
    fn test_activation_location_check() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "location", "dark_forest");
        let registry = Registry::new();

        let expr = parser::parse_expr(r#"{{state:location}} == "dark_forest""#).unwrap();

        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn test_activation_level_gate() {
        let mut ctx = SimpleContext::new();
        ctx.set("char", "level", 12i64);
        let registry = Registry::new();

        let expr = parser::parse_expr("{{char:level}} >= 10 && {{char:level}} < 20").unwrap();

        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(true));

        ctx.set("char", "level", 5i64);
        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(false));
    }

    #[test]
    fn test_activation_compound_condition() {
        let mut ctx = SimpleContext::new();
        ctx.set("state", "quest_active", Value::Bool(true));
        ctx.set("char", "class", "Mage");
        ctx.set("char", "level", 8i64);
        let registry = Registry::new();

        let expr = parser::parse_expr(
            r#"{{state:quest_active}} && {{char:class}} == "Mage" && {{char:level}} > 5"#,
        )
        .unwrap();

        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(true));

        // Flip one condition
        ctx.set("state", "quest_active", Value::Bool(false));
        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(false));
    }

    #[test]
    fn test_activation_truthy_none_is_false() {
        // An unset state variable in lenient mode returns None,
        // which is falsy — useful as a "has this been initialized" check.
        let expr = parser::parse_expr("!none").unwrap();
        let mut ctx = SimpleContext::new();
        let registry = Registry::new();

        let result = eval_expr_value(&expr, &mut ctx, &registry).unwrap();
        assert_eq!(result, Value::Bool(true)); // !none == true
    }
}
// ── Standalone line consumption tests ───────────────────────────────────

#[cfg(test)]
mod standalone_line_tests {
    use super::*;
    use crate::parser;
    use crate::registry::{ClosureCommand, ClosureProcessor};

    fn registry_with_noop() -> Registry {
        let mut r = Registry::new();
        r.register_command(ClosureCommand::new("noop", |_args| Ok(None)));
        r
    }

    fn eval(src: &str, ctx: &mut SimpleContext, registry: &Registry) -> String {
        let template = parser::parse(src).expect("parse failed");
        evaluate(&template, ctx, registry).expect("eval failed")
    }

    // A command indented on its own line. The literal before it is
    // whitespace-only with no newline (line start by construction), which
    // the old check rejected.
    #[test]
    fn test_indented_command_at_start_is_standalone() {
        let mut ctx = SimpleContext::new();
        let registry = registry_with_noop();
        assert_eq!(eval("  $[noop()]\nX", &mut ctx, &registry), "X");
    }

    #[test]
    fn test_standalone_expr_rendering_none_consumes_line() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "gone", Value::None);
        let registry = Registry::new();
        assert_eq!(eval("A\n{{global:gone}}\nB", &mut ctx, &registry), "A\nB");
    }

    #[test]
    fn test_standalone_expr_rendering_none_consumes_indent() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "gone", Value::None);
        let registry = Registry::new();
        assert_eq!(eval("A\n  {{global:gone}}\nB", &mut ctx, &registry), "A\nB");
    }

    #[test]
    fn test_standalone_expr_rendering_whitespace_consumes_line() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "blanks", "   ");
        let registry = Registry::new();
        assert_eq!(eval("A\n{{global:blanks}}\nB", &mut ctx, &registry), "A\nB");
    }

    #[test]
    fn test_standalone_expr_with_content_keeps_line() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "name", "Alice");
        let registry = Registry::new();
        assert_eq!(
            eval("A\n  {{global:name}}\nB", &mut ctx, &registry),
            "A\n  Alice\nB"
        );
    }

    #[test]
    fn test_inline_empty_expr_untouched() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "gone", Value::None);
        let registry = Registry::new();
        assert_eq!(
            eval("A: {{global:gone}}!\nB", &mut ctx, &registry),
            "A: !\nB"
        );
    }

    #[test]
    fn test_standalone_empty_expr_at_end() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "gone", Value::None);
        let registry = Registry::new();
        assert_eq!(eval("A\n  {{global:gone}}", &mut ctx, &registry), "A");
    }

    #[test]
    fn test_consecutive_empty_lines_collapse() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "a", Value::None);
        ctx.set("global", "b", Value::None);
        let registry = Registry::new();
        assert_eq!(
            eval(
                "<Encounter>\n  {{global:a}}\n  {{global:b}}\n</Encounter>",
                &mut ctx,
                &registry
            ),
            "<Encounter>\n</Encounter>"
        );
    }

    #[test]
    fn test_indented_commands_then_content() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "result", "<maid_class>ok</maid_class>");
        let registry = registry_with_noop();
        assert_eq!(
            eval(
                "    $[noop()]\n    $[noop()]\n  {{global:result}}\n",
                &mut ctx,
                &registry
            ),
            "  <maid_class>ok</maid_class>\n"
        );
    }

    // ── Tests below exercise the parser fixes (indented block tags) ──

    #[test]
    fn test_indented_nested_if_else() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "outer", Value::Bool(true));
        ctx.set("global", "inner", Value::Bool(false));
        let registry = Registry::new();
        let src = "<Tag>\n{# if {{global:outer}} #}\n  {# if {{global:inner}} #}\n  A\n  {# else #}\n  B\n  {# endif #}\n{# else #}\nC\n{# endif #}\n</Tag>";
        assert_eq!(eval(src, &mut ctx, &registry), "<Tag>\n  B\n</Tag>");
    }

    #[test]
    fn test_indented_elif_chain() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "x", Value::Number(2.0));
        let registry = Registry::new();
        let src = "A\n  {# if {{global:x}} == 1 #}\n  one\n  {# elif {{global:x}} == 2 #}\n  two\n  {# else #}\n  other\n  {# endif #}\nB";
        assert_eq!(eval(src, &mut ctx, &registry), "A\n  two\nB");
    }

    #[test]
    fn test_indented_command_inside_indented_if() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "go", Value::Bool(true));
        let registry = registry_with_noop();
        let src = "X\n  {# if {{global:go}} #}\n    $[noop()]\n  done\n  {# endif #}\nY";
        assert_eq!(eval(src, &mut ctx, &registry), "X\n  done\nY");
    }

    #[test]
    fn test_multiline_fragment_supplies_line_terminator() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "doc", "line1\nline2\n");
        let registry = Registry::new();
        assert_eq!(
            eval("A\n{{global:doc}}\nB", &mut ctx, &registry),
            "A\nline1\nline2\nB"
        );
    }

    #[test]
    fn test_singleline_fragment_keeps_line_newline() {
        let mut ctx = SimpleContext::new();
        ctx.set("global", "doc", "line1");
        let registry = Registry::new();
        assert_eq!(
            eval("A\n{{global:doc}}\nB", &mut ctx, &registry),
            "A\nline1\nB"
        );
    }
    #[test]
    fn test_inline_processor_then_command() {
        let mut registry = Registry::new();
        registry.register_command(ClosureCommand::new("double", |args| {
            let n = args.get(0).and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Some(Value::Number(n * 2.0)))
        }));
        registry.register_processor(ClosureProcessor::new("test", "bracket", |props| {
            let t = props
                .get("text")
                .and_then(|v| v.as_string())
                .unwrap_or("")
                .to_string();
            Ok(Value::String(format!("[{t}]")))
        }));
        let mut ctx = SimpleContext::new();
        assert_eq!(
            eval(
                r#"@[test.bracket(text: "hi")] $[double(5)]"#,
                &mut ctx,
                &registry
            ),
            "[hi] 10"
        );
    }

    #[test]
    fn test_inline_var_then_command() {
        let mut registry = Registry::new();
        registry.register_command(ClosureCommand::new("double", |args| {
            let n = args.get(0).and_then(|v| v.as_number()).unwrap_or(0.0);
            Ok(Some(Value::Number(n * 2.0)))
        }));
        let mut ctx = SimpleContext::new();
        ctx.set("global", "x", "A");
        assert_eq!(
            eval("{{global:x}} $[double(5)]", &mut ctx, &registry),
            "A 10"
        );
    }
}
