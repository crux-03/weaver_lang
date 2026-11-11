//! Modules: exported values and processors a host hands to its registry.

#![cfg(feature = "modules")]

use std::collections::BTreeMap;

use weaver_lang::{
    CompiledModule, EvalErrorKind, Export, Registry, RenderError, SimpleContext, Value,
    parse_module, render,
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
    assert_eq!(run(src, r#"@[m.greet("Ann")]"#).unwrap(), "Hello, Ann!\n");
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
    assert_eq!(run(src, "@[m.f(a: 1)]").unwrap(), "1\n");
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
    assert_eq!(
        run(src, r#"[@[m.greet("Ann")]]"#).unwrap(),
        "[  Hello, Ann!]"
    );
}
