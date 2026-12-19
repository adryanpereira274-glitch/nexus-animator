//! Formatação e arredondamento iguais aos do Python, para as mensagens e números baterem com o motor antigo.
use serde_json::Value;

/// `round(x)` do Python (empate vai para o par).
pub fn round_int(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// `round(x, n)` do Python: arredonda o valor binário exato, empate para o par (igual ao format do Rust).
pub fn round_to(x: f64, digits: usize) -> f64 {
    format!("{x:.digits$}").parse().unwrap_or(x)
}

fn number(n: &serde_json::Number) -> String {
    if n.is_f64() {
        let f = n.as_f64().unwrap_or(0.0);
        if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { f.to_string() }
    } else {
        n.to_string()
    }
}

/// `repr()` do Python para valores JSON.
pub fn repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        _ => show(v, true),
    }
}

/// `str()` do Python (texto sem aspas no topo).
pub fn str_(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        _ => show(v, true),
    }
}

fn show(v: &Value, _top: bool) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => number(n),
        Value::String(_) => repr(v),
        Value::Array(a) => format!("[{}]", a.iter().map(repr).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter().map(|(k, v)| format!("'{k}': {}", repr(v))).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// `json.dumps(v, ensure_ascii=...)` com os separadores padrão do Python (", " e ": ").
pub fn dumps(v: &Value, ensure_ascii: bool) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => number(n),
        Value::String(s) => {
            let quoted = serde_json::to_string(s).unwrap_or_default();
            if !ensure_ascii {
                return quoted;
            }
            quoted
                .chars()
                .map(|c| if c.is_ascii() { c.to_string() } else {
                    let mut buf = [0u16; 2];
                    c.encode_utf16(&mut buf).iter().map(|u| format!("\\u{u:04x}")).collect()
                })
                .collect()
        }
        Value::Array(a) => format!("[{}]", a.iter().map(|x| dumps(x, ensure_ascii)).collect::<Vec<_>>().join(", ")),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, x)| format!("{}: {}", dumps(&Value::String(k.clone()), ensure_ascii), dumps(x, ensure_ascii)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Número que o Python mostraria: 40 se veio inteiro, 40.5 se não.
pub fn num(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 { format!("{}", x as i64) } else { x.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_like_formatting() {
        assert_eq!(round_int(0.5), 0);
        assert_eq!(round_int(1.5), 2);
        assert_eq!(round_to(0.123455, 5), 0.12345); // binário 0.12345499.. -> igual ao Python
        assert_eq!(repr(&json!({"a": [1, 2.0, null, "x"]})), "{'a': [1, 2.0, None, 'x']}");
        assert_eq!(dumps(&json!({"é": [1, 0.5]}), true), "{\"\\u00e9\": [1, 0.5]}");
    }
}
