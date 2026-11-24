use serde::{
    Deserializer,
    de::{Error, MapAccess, Visitor},
};
use serde_json::{Value, value::RawValue};
use std::fmt;
use std::io::Read;

pub(crate) fn read(reader: impl Read) -> serde_json::Result<Value> {
    let raw: Box<RawValue> = serde_json::from_reader(reader)?;
    value(&raw, 0)
}

// With arbitrary_precision, Value's visitor can mistake an actual JSON object
// for serde_json's internal number representation. Parse containers explicitly;
// only scalar tokens go through that visitor. Opaque output objects stay objects.
fn value(raw: &RawValue, depth: usize) -> serde_json::Result<Value> {
    if depth >= 128 {
        return Err(serde_json::Error::custom("JSON nesting exceeds 128 levels"));
    }
    match raw.get().as_bytes()[0] {
        b'{' => serde_json::Deserializer::from_str(raw.get())
            .deserialize_map(Object(depth))
            .map(Value::Object),
        b'[' => {
            let elements: Vec<Box<RawValue>> = serde_json::from_str(raw.get())?;
            elements
                .iter()
                .map(|raw| value(raw, depth + 1))
                .collect::<serde_json::Result<_>>()
                .map(Value::Array)
        }
        _ => {
            let parsed: Value = serde_json::from_str(raw.get())?;
            if let Value::Number(number) = &parsed {
                let token = number.to_string();
                if token.contains(['.', 'e', 'E'])
                    && !token.parse::<f64>().is_ok_and(f64::is_finite)
                {
                    return Err(serde_json::Error::custom("Non-finite JSON number"));
                }
            }
            Ok(parsed)
        }
    }
}

struct Object(usize);

impl<'de> Visitor<'de> for Object {
    type Value = serde_json::Map<String, Value>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut fields = serde_json::Map::new();
        while let Some((key, raw)) = map.next_entry::<String, Box<RawValue>>()? {
            // Validate overwritten members too, before applying last-value-wins.
            let parsed = value(&raw, self.0 + 1).map_err(A::Error::custom)?;
            fields.insert(key, parsed);
        }
        Ok(fields)
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use serde_json::json;

    #[test]
    fn duplicate_members_do_not_hide_invalid_numbers_or_nesting() {
        assert!(read(br#"{"future":1e400,"future":0}"#.as_slice()).is_err());
        let deep = format!(
            "{{\"future\":{}0{},\"future\":0}}",
            "[".repeat(127),
            "]".repeat(127)
        );
        assert!(read(deep.as_bytes()).is_err());
        assert_eq!(
            read(br#"{"future":1,"future":2}"#.as_slice()).unwrap(),
            json!({"future":2})
        );
    }

    #[test]
    fn nesting_limit_returns_an_error_at_the_boundary() {
        let allowed = format!("{}0{}", "[".repeat(127), "]".repeat(127));
        assert!(read(allowed.as_bytes()).is_ok());
        let rejected = format!("[{allowed}]");
        assert!(read(rejected.as_bytes()).is_err());
    }
}
