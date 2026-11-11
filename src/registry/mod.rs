//! Command and processor registration for weaver-lang.
//!
//! The [`Registry`] stores callable commands and processors that templates
//! can invoke. The host application populates the registry before evaluation.
//!
//! There are two ways to register callables:
//!
//! - **Closure-based**: Use [`ClosureCommand`] or [`ClosureProcessor`] for
//!   simple cases where a full trait implementation would be boilerplate.
//! - **Trait-based**: Implement [`WeaverCommand`] or [`WeaverProcessor`]
//!   directly for more control over signatures and validation. The
//!   `#[weaver_processor]` macro in the `weaver-macros` crate can generate
//!   processor implementations from a function signature.
//!
//! # Signatures describe callables to tooling
//!
//! Every callable declares a [`CommandSignature`] or [`ProcessorSignature`]:
//! a description, a return type, and its parameters with their types and
//! optionality. This is the only view an editor has of what a plugin
//! provides, so the fields are required rather than optional — a callable
//! that cannot describe itself cannot be registered.
//!
//! Hosts read this back with [`Registry::command_signatures`] and
//! [`Registry::processor_signatures`]. Enable the `serde` feature to ship
//! the result to a frontend.
//!
//! Prefer the macros over hand-written signatures. A hand-written signature
//! is an independent claim about code that may not match it; a generated one
//! is derived from the same function the extraction code is, so `required`
//! and `expected_type` cannot drift from what the body actually accepts.

use crate::ast::value::Value;
use crate::error::{EvalError, EvalErrorKind};
use crate::eval::EvalContext;
use std::collections::HashMap;

// ── Trait definitions ───────────────────────────────────────────────────

/// A callable command, invoked via `$[name(args)]` in templates.
///
/// Commands can mutate the evaluation context. Their return value is
/// optional — returning `None` produces no output in template position.
pub trait WeaverCommand: Send + Sync {
    /// Execute the command with pre-evaluated positional arguments.
    ///
    /// A template may also name its arguments (`$[cmd(count: 2)]`). The
    /// registry places those by position using
    /// [`signature`](Self::signature) before calling, so this side always
    /// sees the list; a slot no argument reached is [`Value::None`].
    ///
    /// The command receives mutable access to the evaluation context and
    /// an immutable reference to the registry, allowing it to read/write
    /// variables and invoke other callables.
    fn call(
        &self,
        args: Vec<Value>,
        ctx: &mut dyn EvalContext,
        registry: &Registry,
    ) -> Result<Option<Value>, EvalError>;

    /// Declare this command's identity and parameter expectations.
    fn signature(&self) -> CommandSignature;
}

/// A callable processor, invoked via `@[namespace.name(...)]` in templates.
///
/// Processors return a [`Value`] and are pure computations — they do not
/// receive mutable context access.
pub trait WeaverProcessor: Send + Sync {
    /// Execute the processor with pre-evaluated named properties.
    ///
    /// A template may also write its arguments positionally
    /// (`@[text.repeat("ab", 2)]`). The registry names those from
    /// [`signature`](Self::signature) before calling, so this side always
    /// sees the map.
    fn call(&self, properties: HashMap<String, Value>) -> Result<Value, EvalError>;

    /// Declare this processor's identity and property expectations.
    fn signature(&self) -> ProcessorSignature;
}

// ── Call arguments ──────────────────────────────────────────────────────

/// Arguments to a callable, as written at the call site.
///
/// A processor's `call` receives named properties and a command's receives
/// a positional list, but a template may write either form for either
/// callable. This is the thing in between: the arguments as written, which
/// the registry maps onto what the callable expects using its declared
/// signature.
///
/// The mapping is only consulted when the two disagree. An all-named call
/// to a processor and an all-positional call to a command never look at a
/// signature at all, so a callable that declares nothing keeps working
/// exactly as it always did.
#[derive(Debug, Clone, Default)]
pub struct CallArgs {
    args: Vec<(Option<String>, Value)>,
}

impl CallArgs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an argument written without a name.
    pub fn positional(&mut self, value: Value) {
        self.args.push((None, value));
    }

    /// Append an argument written as `name: value`.
    pub fn named(&mut self, name: impl Into<String>, value: Value) {
        self.args.push((Some(name.into()), value));
    }

    pub fn len(&self) -> usize {
        self.args.len()
    }

    pub fn is_empty(&self) -> bool {
        self.args.is_empty()
    }

    /// Whether any argument was written without a name.
    pub fn has_positional(&self) -> bool {
        self.args.iter().any(|(name, _)| name.is_none())
    }

    /// Whether any argument was written with a name.
    pub fn has_named(&self) -> bool {
        self.args.iter().any(|(name, _)| name.is_some())
    }

    /// Map these arguments onto the named properties a processor takes.
    ///
    /// `signature` is needed only to name positional arguments, and may be
    /// `None` when there are none to name.
    pub fn into_properties(
        self,
        signature: Option<&ProcessorSignature>,
        namespace: &str,
        name: &str,
    ) -> Result<HashMap<String, Value>, EvalError> {
        let declared = signature.map(|s| s.properties.as_slice()).unwrap_or(&[]);
        let mut out = HashMap::with_capacity(self.args.len());
        let mut next = 0;

        for (arg_name, value) in self.args {
            let key = match arg_name {
                Some(key) => key,
                None => {
                    let Some(def) = declared.get(next) else {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError,
                            if declared.is_empty() {
                                format!(
                                    "processor {namespace}.{name} declares no properties, so a positional argument cannot be matched to one — write it as `key: value`"
                                )
                            } else {
                                format!(
                                    "processor {namespace}.{name} declares {} properties, got a positional argument at position {}",
                                    declared.len(),
                                    next + 1
                                )
                            },
                        ));
                    };
                    next += 1;
                    def.key.clone()
                }
            };

            if out.insert(key.clone(), value).is_some() {
                return Err(EvalError::new(
                    EvalErrorKind::TypeError,
                    format!("processor {namespace}.{name} was given {key} twice"),
                ));
            }
        }
        Ok(out)
    }

    /// Map these arguments onto the positional list a command takes.
    ///
    /// `signature` is needed only to place named arguments, and may be
    /// `None` when there are none to place. A slot no argument reached —
    /// because a later parameter was named — is filled with
    /// [`Value::None`], which is what a command already sees for an
    /// argument that was never supplied.
    pub fn into_params(
        self,
        signature: Option<&CommandSignature>,
        name: &str,
    ) -> Result<Vec<Value>, EvalError> {
        let declared = signature.map(|s| s.params.as_slice()).unwrap_or(&[]);
        let mut slots: Vec<Option<Value>> = Vec::with_capacity(self.args.len());
        let mut next = 0;

        for (arg_name, value) in self.args {
            let index = match &arg_name {
                None => {
                    let index = next;
                    next += 1;
                    index
                }
                Some(arg_name) => {
                    let Some(index) = declared.iter().position(|p| &p.name == arg_name) else {
                        return Err(EvalError::new(
                            EvalErrorKind::TypeError,
                            if declared.is_empty() {
                                format!(
                                    "command {name} declares no parameters, so `{arg_name}:` cannot be matched to one — pass it positionally"
                                )
                            } else {
                                format!("command {name} has no parameter named {arg_name}")
                            },
                        ));
                    };
                    index
                }
            };

            if index >= slots.len() {
                slots.resize_with(index + 1, || None);
            }
            if slots[index].is_some() {
                let which = declared
                    .get(index)
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| format!("argument {}", index + 1));
                return Err(EvalError::new(
                    EvalErrorKind::TypeError,
                    format!("command {name} was given {which} twice"),
                ));
            }
            slots[index] = Some(value);
        }

        Ok(slots
            .into_iter()
            .map(|slot| slot.unwrap_or(Value::None))
            .collect())
    }
}

/// All-named arguments, as a processor's `call` already receives them.
impl From<HashMap<String, Value>> for CallArgs {
    fn from(map: HashMap<String, Value>) -> Self {
        Self {
            args: map.into_iter().map(|(k, v)| (Some(k), v)).collect(),
        }
    }
}

/// All-positional arguments, as a command's `call` already receives them.
impl From<Vec<Value>> for CallArgs {
    fn from(values: Vec<Value>) -> Self {
        Self {
            args: values.into_iter().map(|v| (None, v)).collect(),
        }
    }
}

// ── Signatures ──────────────────────────────────────────────────────────

/// Describes a command: its identity, what it does, and what it expects.
///
/// Every field is public and required. Signatures are the only description
/// of a callable that tooling — editor autocompletion, plugin browsers,
/// generated docs — can see, so a callable that cannot describe itself
/// cannot be registered.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CommandSignature {
    pub name: String,
    /// One line, imperative, no trailing period: "Set a variable in a
    /// writable scope."
    pub description: String,
    /// The type this command evaluates to in template position.
    /// [`ValueType::None`] for commands that exist only for their effect.
    pub returns: ValueType,
    pub params: Vec<ParamDef>,
    /// Whether the command takes `&mut dyn EvalContext` — that is, whether
    /// calling it can change evaluation state. Derived by the
    /// `#[weaver_command]` macro from the presence of a `ctx` parameter.
    pub mutates_context: bool,
}

/// Describes a processor: its identity, what it does, and what it expects.
///
/// See [`CommandSignature`] on why every field is required.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProcessorSignature {
    pub namespace: String,
    pub name: String,
    /// One line, imperative, no trailing period: "Uppercase a string."
    pub description: String,
    /// The type this processor evaluates to. Processors always produce a
    /// value, so this is rarely [`ValueType::None`].
    pub returns: ValueType,
    pub properties: Vec<PropertyDef>,
}

/// A positional parameter definition for a command signature.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParamDef {
    pub name: String,
    /// May be empty — a parameter whose name and type say enough.
    pub description: String,
    pub expected_type: Option<ValueType>,
    pub required: bool,
}

/// A named property definition for a processor signature.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PropertyDef {
    pub key: String,
    /// May be empty — a property whose key and type say enough.
    pub description: String,
    pub expected_type: Option<ValueType>,
    pub required: bool,
}

/// Type tag used in signatures for runtime validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ValueType {
    String,
    Number,
    Bool,
    Array,
    /// A string-keyed map. Mirrors [`Value::Object`].
    Object,
    /// The absence of a value. Mirrors [`Value::None`] — used as a return
    /// type for commands that produce no output in template position.
    None,
    /// Accepts any value type.
    Any,
}

impl ValueType {
    /// Check whether a runtime [`Value`] matches this type expectation.
    pub fn matches(&self, value: &Value) -> bool {
        match self {
            ValueType::Any => true,
            ValueType::String => matches!(value, Value::String(_)),
            ValueType::Number => matches!(value, Value::Number(_)),
            ValueType::Bool => matches!(value, Value::Bool(_)),
            ValueType::Array => matches!(value, Value::Array(_)),
            ValueType::Object => matches!(value, Value::Object(_)),
            ValueType::None => matches!(value, Value::None),
        }
    }
}

// ── Registry ────────────────────────────────────────────────────────────

/// Stores registered commands and processors for use during evaluation.
///
/// The host creates and populates a `Registry`, then passes it to the
/// evaluator. Processors are keyed by `"namespace.name"`, commands by name.
///
/// ```rust
/// use weaver_lang::{Registry, ClosureCommand, ClosureProcessor, Value};
///
/// let mut registry = Registry::new();
///
/// registry.register_processor(ClosureProcessor::new("math", "add", |props| {
///     let a = props.get("a").and_then(|v| v.as_number()).unwrap_or(0.0);
///     let b = props.get("b").and_then(|v| v.as_number()).unwrap_or(0.0);
///     Ok(Value::Number(a + b))
/// }));
/// ```
pub struct Registry {
    commands: HashMap<String, Box<dyn WeaverCommand>>,
    processors: HashMap<String, Box<dyn WeaverProcessor>>,
    /// Entity kinds a WTN input may declare a `Ref<...>` to. Held as
    /// a sorted set so an editor frontend gets a stable listing.
    #[cfg(feature = "inputs")]
    kinds: std::collections::BTreeSet<String>,
    /// Modules by namespace; their processors answer `@[namespace.name()]`.
    #[cfg(feature = "modules")]
    modules: HashMap<String, std::sync::Arc<crate::ast::doc::Module>>,
}

impl Registry {
    pub fn new() -> Self {
        Self {
            commands: HashMap::new(),
            processors: HashMap::new(),
            #[cfg(feature = "inputs")]
            kinds: std::collections::BTreeSet::new(),
            #[cfg(feature = "modules")]
            modules: HashMap::new(),
        }
    }

    /// Declare an entity kind that `Ref<Kind>` may name.
    ///
    /// ```rust
    /// # use weaver_lang::Registry;
    /// let mut registry = Registry::new();
    /// registry.register_kind("Character");
    /// assert!(registry.has_kind("Character"));
    /// ```
    #[cfg(feature = "inputs")]
    pub fn register_kind(&mut self, kind: impl Into<String>) {
        self.kinds.insert(kind.into());
    }

    #[cfg(feature = "inputs")]
    pub fn has_kind(&self, kind: &str) -> bool {
        self.kinds.contains(kind)
    }

    /// Every registered kind, sorted.
    #[cfg(feature = "inputs")]
    pub fn kinds(&self) -> impl Iterator<Item = &str> {
        self.kinds.iter().map(String::as_str)
    }

    /// Make a module's processors callable as `@[namespace.name(...)]`.
    /// A module already under `namespace` is replaced.
    ///
    /// A module processor shadows a processor registered under the same
    /// name. Exported values are not reachable this way: read them with
    /// [`CompiledModule::values`](crate::CompiledModule::values) and expose
    /// them through the host's [`EvalContext`].
    #[cfg(feature = "modules")]
    pub fn add_module(&mut self, namespace: impl Into<String>, module: crate::CompiledModule) {
        self.modules.insert(namespace.into(), module.module);
    }

    #[cfg(feature = "modules")]
    pub(crate) fn module_processor(
        &self,
        namespace: &str,
        name: &str,
    ) -> Option<&crate::ast::doc::ModuleProcessor> {
        self.modules
            .get(namespace)?
            .exports
            .iter()
            .find_map(|e| match e {
                crate::ast::doc::Export::Processor(f) if f.name == name => Some(f),
                _ => None,
            })
    }

    /// Register a command. If a command with the same name already exists,
    /// it is replaced.
    pub fn register_command(&mut self, cmd: impl WeaverCommand + 'static) {
        let sig = cmd.signature();
        self.commands.insert(sig.name.clone(), Box::new(cmd));
    }

    /// Register a processor. If a processor with the same namespace and
    /// name already exists, it is replaced.
    pub fn register_processor(&mut self, proc: impl WeaverProcessor + 'static) {
        let sig = proc.signature();
        let key = format!("{}.{}", sig.namespace, sig.name);
        self.processors.insert(key, Box::new(proc));
    }

    /// Every registered command's signature, in unspecified order.
    ///
    /// Intended for tooling: an editor lists these to offer completions and
    /// hovers. Sort by [`CommandSignature::name`] if you need stable output.
    pub fn command_signatures(&self) -> Vec<CommandSignature> {
        self.commands.values().map(|c| c.signature()).collect()
    }

    /// Every callable processor's signature, in unspecified order.
    pub fn processor_signatures(&self) -> Vec<ProcessorSignature> {
        let signatures = self.processors.values().map(|p| p.signature());
        #[cfg(feature = "modules")]
        let signatures = signatures
            .filter(|s| self.module_processor(&s.namespace, &s.name).is_none())
            .chain(self.modules.iter().flat_map(|(namespace, module)| {
                module.exports.iter().filter_map(move |e| match e {
                    crate::ast::doc::Export::Processor(f) => Some(module_signature(namespace, f)),
                    _ => None,
                })
            }));
        signatures.collect()
    }

    /// One command's signature, or `None` if it is not registered.
    pub fn command_signature(&self, name: &str) -> Option<CommandSignature> {
        self.commands.get(name).map(|c| c.signature())
    }

    /// One processor's signature, or `None` if it is not registered.
    pub fn processor_signature(&self, namespace: &str, name: &str) -> Option<ProcessorSignature> {
        #[cfg(feature = "modules")]
        if let Some(f) = self.module_processor(namespace, name) {
            return Some(module_signature(namespace, f));
        }
        self.processors
            .get(&format!("{namespace}.{name}"))
            .map(|p| p.signature())
    }

    /// Dispatch a command call. Returns [`EvalError`] if the command
    /// is not registered.
    pub fn call_command(
        &self,
        name: &str,
        args: impl Into<CallArgs>,
        ctx: &mut dyn EvalContext,
    ) -> Result<Option<Value>, EvalError> {
        match self.commands.get(name) {
            Some(cmd) => {
                let args = args.into();
                // The signature is only needed to place a named argument.
                let signature = args.has_named().then(|| cmd.signature());
                cmd.call(args.into_params(signature.as_ref(), name)?, ctx, self)
            }
            None => Err(EvalError::undefined_command(name)),
        }
    }

    /// Dispatch a processor call. Returns [`EvalError`] if the processor
    /// is not registered.
    pub fn call_processor(
        &self,
        namespace: &str,
        name: &str,
        args: impl Into<CallArgs>,
    ) -> Result<Value, EvalError> {
        let key = format!("{namespace}.{name}");
        match self.processors.get(&key) {
            Some(proc) => {
                let args = args.into();
                // The signature is only needed to name a positional argument.
                let signature = args.has_positional().then(|| proc.signature());
                proc.call(args.into_properties(signature.as_ref(), namespace, name)?)
            }
            None => Err(EvalError::undefined_processor(namespace, name)),
        }
    }
}

/// A module processor's signature: its doc comment as the description, its
/// parameters as properties in declaration order, and its declared types
/// narrowed to the [`ValueType`] that carries each.
#[cfg(feature = "modules")]
pub(crate) fn module_signature(
    namespace: &str,
    f: &crate::ast::doc::ModuleProcessor,
) -> ProcessorSignature {
    use crate::ast::doc::{InputType, ReturnType};
    let value_type = |ty: &InputType| match ty {
        InputType::String | InputType::Enum(_) => ValueType::String,
        InputType::Number | InputType::Range(..) => ValueType::Number,
        InputType::Bool => ValueType::Bool,
        InputType::List(_) => ValueType::Array,
        InputType::Object(_) | InputType::Span(..) => ValueType::Object,
        // An id is whatever the host says one is.
        InputType::Ref(_) => ValueType::Any,
    };
    let returns = match &f.returns {
        None => ValueType::Any,
        Some(ReturnType::None) => ValueType::None,
        Some(ReturnType::Value(ty)) => value_type(ty),
    };
    ProcessorSignature {
        namespace: namespace.to_string(),
        name: f.name.clone(),
        description: f.doc.clone().unwrap_or_default(),
        returns,
        properties: f
            .params
            .iter()
            .map(|p| PropertyDef {
                key: p.name.clone(),
                description: p.doc.clone().unwrap_or_default(),
                expected_type: Some(value_type(&p.ty)),
                required: p.is_required(),
            })
            .collect(),
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

// ── Closure-based convenience wrappers ──────────────────────────────────

/// A [`WeaverCommand`] implementation backed by a closure.
///
/// Use this for simple commands where implementing the trait manually
/// would be boilerplate. Note: closure commands do not receive context
/// or registry access. For commands that need to mutate state, implement
/// [`WeaverCommand`] directly.
///
/// ```rust
/// use weaver_lang::{ClosureCommand, Value};
///
/// let cmd = ClosureCommand::new("greet", |args| {
///     let name = args.get(0).and_then(|v| v.as_string()).unwrap_or("world");
///     Ok(Some(Value::String(format!("Hello, {name}!"))))
/// });
/// ```
pub struct ClosureCommand<F>
where
    F: Fn(Vec<Value>) -> Result<Option<Value>, EvalError> + Send + Sync,
{
    sig: CommandSignature,
    func: F,
}

impl<F> ClosureCommand<F>
where
    F: Fn(Vec<Value>) -> Result<Option<Value>, EvalError> + Send + Sync,
{
    /// Create a closure command. The signature starts undescribed and
    /// untyped — `returns` is [`ValueType::Any`] and there are no declared
    /// params. Use [`describe`](Self::describe), [`returns`](Self::returns)
    /// and [`param`](Self::param) to fill it in; anything left blank shows
    /// up blank in editors.
    pub fn new(name: impl Into<String>, func: F) -> Self {
        Self {
            sig: CommandSignature {
                name: name.into(),
                description: String::new(),
                returns: ValueType::Any,
                params: Vec::new(),
                mutates_context: false,
            },
            func,
        }
    }

    /// Set the one-line description shown in editor hovers.
    pub fn describe(mut self, description: impl Into<String>) -> Self {
        self.sig.description = description.into();
        self
    }

    /// Declare what this command evaluates to in template position.
    pub fn returns(mut self, returns: ValueType) -> Self {
        self.sig.returns = returns;
        self
    }

    /// Append a positional parameter. Order of calls is argument order,
    /// and the name is what a named call matches against.
    pub fn param(
        mut self,
        name: impl Into<String>,
        expected_type: ValueType,
        required: bool,
    ) -> Self {
        self.sig.params.push(ParamDef {
            name: name.into(),
            description: String::new(),
            expected_type: Some(expected_type),
            required,
        });
        self
    }
}

impl<F> WeaverCommand for ClosureCommand<F>
where
    F: Fn(Vec<Value>) -> Result<Option<Value>, EvalError> + Send + Sync,
{
    fn call(
        &self,
        args: Vec<Value>,
        _ctx: &mut dyn EvalContext,
        _registry: &Registry,
    ) -> Result<Option<Value>, EvalError> {
        (self.func)(args)
    }

    fn signature(&self) -> CommandSignature {
        self.sig.clone()
    }
}

/// A [`WeaverProcessor`] implementation backed by a closure.
///
/// Use this for simple processors where implementing the trait manually
/// would be boilerplate.
///
/// ```rust
/// use weaver_lang::{ClosureProcessor, Value};
///
/// let proc = ClosureProcessor::new("core", "echo", |props| {
///     Ok(props.get("message").cloned().unwrap_or(Value::None))
/// });
/// ```
pub struct ClosureProcessor<F>
where
    F: Fn(HashMap<String, Value>) -> Result<Value, EvalError> + Send + Sync,
{
    sig: ProcessorSignature,
    func: F,
}

impl<F> ClosureProcessor<F>
where
    F: Fn(HashMap<String, Value>) -> Result<Value, EvalError> + Send + Sync,
{
    /// Create a closure processor. As with [`ClosureCommand::new`], the
    /// signature starts undescribed — fill it in with
    /// [`describe`](Self::describe), [`returns`](Self::returns) and
    /// [`property`](Self::property).
    pub fn new(namespace: impl Into<String>, name: impl Into<String>, func: F) -> Self {
        Self {
            sig: ProcessorSignature {
                namespace: namespace.into(),
                name: name.into(),
                description: String::new(),
                returns: ValueType::Any,
                properties: Vec::new(),
            },
            func,
        }
    }

    /// Set the one-line description shown in editor hovers.
    pub fn describe(mut self, description: impl Into<String>) -> Self {
        self.sig.description = description.into();
        self
    }

    /// Declare what this processor evaluates to.
    pub fn returns(mut self, returns: ValueType) -> Self {
        self.sig.returns = returns;
        self
    }

    /// Declare a named property this processor reads.
    ///
    /// Order matters: it is the order a positional call fills them in.
    pub fn property(
        mut self,
        key: impl Into<String>,
        expected_type: ValueType,
        required: bool,
    ) -> Self {
        self.sig.properties.push(PropertyDef {
            key: key.into(),
            description: String::new(),
            expected_type: Some(expected_type),
            required,
        });
        self
    }
}

impl<F> WeaverProcessor for ClosureProcessor<F>
where
    F: Fn(HashMap<String, Value>) -> Result<Value, EvalError> + Send + Sync,
{
    fn call(&self, properties: HashMap<String, Value>) -> Result<Value, EvalError> {
        (self.func)(properties)
    }

    fn signature(&self) -> ProcessorSignature {
        self.sig.clone()
    }
}
