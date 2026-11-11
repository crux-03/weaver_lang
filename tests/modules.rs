//! Modules: exported values and processors a host hands to its registry.

#![cfg(feature = "modules")]

use std::collections::BTreeMap;

use weaver_lang::{
    CompiledModule, EvalErrorKind, EvalOptions, Export, InputType, Registry, RenderError,
    ReturnType, SimpleContext, Value, parse_module, registry::ValueType, render,
};

const COMBAT: &str = r#"
// module "combat"
export hit_table = [1, 2, 4, 8]

export proc damage(base: number, mult: number = 1)
  {# return {{input:base}} * {{input:mult}} #}
{# endproc #}
"#;

fn registry_with(source: &str) -> Registry {
    let mut registry = Registry::new();
    registry.add_module("m", CompiledModule::compile(source).unwrap());
    registry
}

fn run(source: &str, template: &str) -> Result<String, RenderError> {
    render(template, &mut SimpleContext::new(), &registry_with(source))
}

#[test]
fn both_export_forms_parse() {
    let module = parse_module(COMBAT).unwrap();
    assert_eq!(module.exports.len(), 2);
    assert!(matches!(&module.exports[0], Export::Value { name, .. } if name == "hit_table"));
    match &module.exports[1] {
        Export::Processor(f) => {
            assert_eq!(f.name, "damage");
            assert_eq!(f.params.len(), 2);
            assert!(f.params[0].is_required());
            assert!(!f.params[1].is_required());
        }
        other => panic!("expected a processor, got {other:?}"),
    }
}

#[test]
fn an_empty_module_parses() {
    assert!(
        parse_module("  // nothing here\n")
            .unwrap()
            .exports
            .is_empty()
    );
}

#[test]
fn a_duplicate_export_is_a_parse_error() {
    let errors = parse_module("export a = 1\nexport proc a()\n{# endproc #}").unwrap_err();
    assert!(errors[0].message.contains("duplicate export: a"));
}

#[test]
fn a_duplicate_parameter_is_a_parse_error() {
    let errors = parse_module("export proc f(a: number, a: string)\n{# endproc #}").unwrap_err();
    assert!(errors[0].message.contains("duplicate input: a"));
}

#[test]
fn a_malformed_default_is_a_parse_error() {
    assert!(parse_module("export proc f(a: number = )\n{# endproc #}").is_err());
}

#[test]
fn a_missing_endproc_is_a_parse_error() {
    assert!(parse_module("export proc f()\nbody").is_err());
}

#[test]
fn break_outside_a_loop_in_a_body_is_a_parse_error() {
    assert!(parse_module("export proc f()\n{# break #}\n{# endproc #}").is_err());
}

#[test]
fn a_module_processor_is_callable_like_any_other() {
    assert_eq!(run(COMBAT, "@[m.damage(base: 3, mult: 2)]").unwrap(), "6");
    assert_eq!(run(COMBAT, "@[m.damage(3, 2)]").unwrap(), "6");
    assert_eq!(run(COMBAT, "@[m.damage(3)]").unwrap(), "3");
}

#[test]
fn a_body_without_return_yields_its_text() {
    let src = "export proc greet(name: string)\nHello, {{input:name}}!\n{# endproc #}";
    assert_eq!(run(src, r#"@[m.greet("Ann")]"#).unwrap(), "Hello, Ann!");
}

#[test]
fn a_missing_required_argument_is_an_error() {
    match run(COMBAT, "@[m.damage(mult: 2)]") {
        Err(RenderError::Eval(e)) => assert!(e.message.contains("missing required input: base")),
        other => panic!("expected an eval error, got {other:?}"),
    }
}

#[test]
fn an_ill_typed_default_fails_when_used() {
    let src = r#"export proc f(a: number = "x")
{{input:a}}
{# endproc #}"#;
    match run(src, "@[m.f()]") {
        Err(RenderError::Eval(e)) => assert_eq!(e.kind, EvalErrorKind::TypeError),
        other => panic!("expected a type error, got {other:?}"),
    }
    assert_eq!(run(src, "@[m.f(a: 1)]").unwrap(), "1");
}

#[test]
fn a_body_does_not_see_the_callers_loop_bindings() {
    let src = "export proc f()\n{{x}}\n{# endproc #}";
    assert!(run(src, "{# foreach x in [1] #}@[m.f()]{# endforeach #}").is_err());
}

#[test]
fn processors_may_call_each_other() {
    let src = r#"
export proc double(n: number)
{# return {{input:n}} * 2 #}
{# endproc #}
export proc quad(n: number)
{# return @[m.double(@[m.double({{input:n}})])] #}
{# endproc #}
"#;
    assert_eq!(run(src, "@[m.quad(3)]").unwrap(), "12");
}

#[test]
fn runaway_recursion_is_a_resource_error() {
    let src = "export proc f()\n{# return @[m.f()] #}\n{# endproc #}";
    match run(src, "@[m.f()]") {
        Err(RenderError::Eval(e)) => assert_eq!(e.kind, EvalErrorKind::ResourceLimit),
        other => panic!("expected a resource error, got {other:?}"),
    }
}

#[test]
fn values_are_evaluated_for_the_host() {
    let module = CompiledModule::compile(COMBAT).unwrap();
    let values = module
        .values(&mut SimpleContext::new(), &Registry::new())
        .unwrap();
    assert_eq!(
        values,
        BTreeMap::from([(
            "hit_table".to_string(),
            Value::Array(vec![1.into(), 2.into(), 4.into(), 8.into()])
        )])
    );
}

#[test]
fn parameters_carry_their_doc_comments() {
    let module = parse_module(
        "export proc f(\n  // the base\n  base: number\n  mult: number = 1\n)\n{# endproc #}",
    )
    .unwrap();
    let Export::Processor(f) = &module.exports[0] else {
        panic!()
    };
    assert_eq!(f.params[0].doc.as_deref(), Some("the base"));
    assert_eq!(f.params[1].doc, None);
}

#[test]
fn a_trim_marker_on_endproc_drops_the_trailing_newline() {
    let src = "export proc greet(name: string)\n  Hello, {{input:name}}!\n  {#- endproc #}";
    assert_eq!(run(src, r#"[@[m.greet("Ann")]]"#).unwrap(), "[Hello, Ann!]");
}

#[test]
fn an_indented_body_is_dedented() {
    let src = "export proc loud(s: string)\n  {{input:s}}!\n{# endproc #}";
    assert_eq!(
        run(src, r#"A @[m.loud("WYRM")] sleeps."#).unwrap(),
        "A WYRM! sleeps."
    );
}

#[test]
fn dedent_keeps_indentation_beyond_the_shared_part() {
    let src = r#"
export proc list(items: [string])
    Items:

    {# foreach i in {{input:items}} #}
      - {{i}}
    {# endforeach #}
    done
{# endproc #}
"#;
    assert_eq!(
        run(src, r#"@[m.list(["a", "b"])]"#).unwrap(),
        "Items:\n\n  - a\n  - b\ndone"
    );
}

#[test]
fn exports_carry_their_doc_comments_and_spans() {
    let src = "// Hits per tier.\n// Doubles each time.\nexport hit_table = [1, 2]\n\n// detached\n\nexport proc f()\n{# endproc #}\n// Rolls.\nexport proc roll(n: number)\n{# endproc #}";
    let module = parse_module(src).unwrap();
    let Export::Value {
        doc,
        name_span,
        span,
        ..
    } = &module.exports[0]
    else {
        panic!()
    };
    assert_eq!(doc.as_deref(), Some("Hits per tier.\nDoubles each time."));
    assert_eq!(&src[name_span.start..name_span.end], "hit_table");
    assert_eq!(&src[span.start..span.end], "export hit_table = [1, 2]");

    let Export::Processor(f) = &module.exports[1] else {
        panic!()
    };
    assert_eq!(f.doc, None);
    let Export::Processor(roll) = &module.exports[2] else {
        panic!()
    };
    assert_eq!(roll.doc.as_deref(), Some("Rolls."));
    assert_eq!(&src[roll.name_span.start..roll.name_span.end], "roll");
    assert_eq!(
        &src[roll.span.start..roll.span.end],
        "export proc roll(n: number)"
    );
}

#[test]
fn module_processors_are_listed_with_their_docs() {
    let mut registry = registry_with(
        "// Damage after the multiplier.\nexport proc damage(\n  // The unmodified hit\n  base: number\n  mult: number = 1\n)\n{# endproc #}",
    );
    registry.register_processor(weaver_lang::ClosureProcessor::new("m", "damage", |_| {
        Ok(Value::None)
    }));

    let signatures = registry.processor_signatures();
    assert_eq!(signatures.len(), 1, "the shadowed processor is not listed");
    let sig = registry.processor_signature("m", "damage").unwrap();
    assert_eq!(sig.description, "Damage after the multiplier.");
    assert_eq!(sig.description, signatures[0].description);
    assert_eq!(sig.properties[0].key, "base");
    assert_eq!(sig.properties[0].description, "The unmodified hit");
    assert_eq!(sig.properties[0].expected_type, Some(ValueType::Number));
    assert!(sig.properties[0].required);
    assert!(!sig.properties[1].required);
}

#[test]
fn a_compiled_module_can_be_shared_between_registries() {
    let module = CompiledModule::compile(COMBAT).unwrap();
    for _ in 0..2 {
        let mut registry = Registry::new();
        registry.add_module("m", module.clone());
        let out = render("@[m.damage(3)]", &mut SimpleContext::new(), &registry).unwrap();
        assert_eq!(out, "3");
    }
}

#[test]
fn values_respect_evaluation_limits() {
    let module = CompiledModule::compile(
        "export big = [{# foreach a in [1, 2, 3, 4] #}{{a}}{# endforeach #}]",
    )
    .unwrap();
    let err = module
        .values_with_options(
            &mut SimpleContext::new(),
            &Registry::new(),
            EvalOptions::new().max_iterations(2),
        )
        .unwrap_err();
    assert_eq!(err.kind, EvalErrorKind::ResourceLimit);
}

#[test]
fn a_return_type_is_parsed_and_listed() {
    let src = "export proc f(n: number) -> [number]\n{# return [{{input:n}}] #}\n{# endproc #}";
    let module = parse_module(src).unwrap();
    let Export::Processor(f) = &module.exports[0] else {
        panic!()
    };
    assert_eq!(
        f.returns,
        Some(ReturnType::Value(InputType::List(Box::new(
            InputType::Number
        ))))
    );
    assert_eq!(
        &src[f.span.start..f.span.end],
        "export proc f(n: number) -> [number]"
    );

    let registry = registry_with(src);
    let sig = registry.processor_signature("m", "f").unwrap();
    assert_eq!(sig.returns, ValueType::Array);
    assert_eq!(
        registry_with(COMBAT)
            .processor_signature("m", "damage")
            .unwrap()
            .returns,
        ValueType::Any
    );
}

#[test]
fn a_return_value_is_checked_against_its_type() {
    let src = r#"
export proc ok(n: number) -> number
  {# return {{input:n}} * 2 #}
{# endproc #}
export proc text() -> string
  plain
{# endproc #}
export proc wrong() -> number
  12
{# endproc #}
export proc bounded(n: number) -> range(0, 3)
  {# return {{input:n}} #}
{# endproc #}
"#;
    assert_eq!(run(src, "@[m.ok(2)]").unwrap(), "4");
    assert_eq!(run(src, "@[m.text()]").unwrap(), "plain");
    assert_eq!(run(src, "@[m.bounded(3)]").unwrap(), "3");
    // A text body is a string, whatever it looks like.
    match run(src, "@[m.wrong()]") {
        Err(RenderError::Eval(e)) => assert_eq!(e.kind, EvalErrorKind::TypeError),
        other => panic!("expected a type error, got {other:?}"),
    }
    match run(src, "@[m.bounded(4)]") {
        Err(RenderError::Eval(e)) => {
            assert_eq!(
                e.message,
                "return value of bounded: 4 is outside range(0, 3)"
            )
        }
        other => panic!("expected a type error, got {other:?}"),
    }
}

#[test]
fn a_none_return_type_admits_only_none() {
    let src = r#"
export proc quiet() -> none
  {# return #}
{# endproc #}
export proc loud() -> none
  {# return 1 #}
{# endproc #}
"#;
    assert_eq!(run(src, "[@[m.quiet()]]").unwrap(), "[]");
    match run(src, "@[m.loud()]") {
        Err(RenderError::Eval(e)) => assert_eq!(e.kind, EvalErrorKind::TypeError),
        other => panic!("expected a type error, got {other:?}"),
    }
    assert_eq!(
        registry_with(src)
            .processor_signature("m", "quiet")
            .unwrap()
            .returns,
        ValueType::None
    );
}

#[test]
fn an_arrow_without_a_type_is_a_parse_error() {
    for src in [
        "export proc f() ->\n{# endproc #}",
        "export proc f() -> nubmer\n{# endproc #}",
    ] {
        let errors = parse_module(src).unwrap_err();
        assert!(errors[0].message.contains("expected a return type"));
    }
}
