package json

type parsedTag struct {
	name       string
	ignore     bool
	omitEmpty  bool
	omitZero   bool
	stringWrap bool
}

func parseStructTag(rawTag string) (parsedTag, bool) {
	val, ok := lookupStructTagValue(rawTag, "json")
	if !ok {
		return parsedTag{}, false
	}
	if val == "-" {
		return parsedTag{ignore: true}, true
	}

	var out parsedTag
	comma := -1
	for i := 0; i < len(val); i++ {
		if val[i] == ',' {
			comma = i
			break
		}
	}
	if comma < 0 {
		if isValidTagName(val) {
			out.name = val
		}
		return out, true
	}

	head := val[:comma]
	if head == "-" {
		// `json:"-,"` names the JSON field literally "-".
		out.name = "-"
	} else if isValidTagName(head) {
		out.name = head
	}

	opts := val[comma+1:]
	for len(opts) > 0 {
		next := -1
		for i := 0; i < len(opts); i++ {
			if opts[i] == ',' {
				next = i
				break
			}
		}
		var item string
		if next < 0 {
			item = opts
			opts = ""
		} else {
			item = opts[:next]
			opts = opts[next+1:]
		}
		switch item {
		case "omitempty":
			out.omitEmpty = true
		case "omitzero":
			out.omitZero = true
		case "string":
			out.stringWrap = true
		}
	}
	return out, true
}

func isValidTagName(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		// Control chars, quotes, and backslashes are disallowed in custom tag names;
		// Unicode letters/digits and standard punctuation are allowed.
		if c < 0x20 || c == '"' || c == '\\' {
			return false
		}
	}
	return true
}

func lookupStructTagValue(tag, targetKey string) (string, bool) {
	for len(tag) > 0 {
		i := 0
		for i < len(tag) && tag[i] == ' ' {
			i++
		}
		tag = tag[i:]
		if len(tag) == 0 {
			break
		}
		i = 0
		for i < len(tag) && tag[i] > ' ' && tag[i] != ':' && tag[i] != '"' && tag[i] != 0x7F {
			i++
		}
		if i == 0 || i+1 >= len(tag) || tag[i] != ':' || tag[i+1] != '"' {
			break
		}
		key := tag[:i]
		tag = tag[i+1:]
		i = 1
		hasEscape := false
		for i < len(tag) && tag[i] != '"' {
			if tag[i] == '\\' {
				hasEscape = true
				i++
			}
			i++
		}
		if i >= len(tag) {
			break
		}
		quoted := tag[:i+1]
		tag = tag[i+1:]
		if key == targetKey {
			if !hasEscape {
				return quoted[1 : len(quoted)-1], true
			}
			return unescapeTagLiteral(quoted[1 : len(quoted)-1]), true
		}
	}
	return "", false
}

func unescapeTagLiteral(inner string) string {
	out := make([]byte, 0, len(inner))
	for i := 0; i < len(inner); i++ {
		c := inner[i]
		if c == '\\' && i+1 < len(inner) {
			i++
			switch inner[i] {
			case 'n':
				out = append(out, '\n')
			case 'r':
				out = append(out, '\r')
			case 't':
				out = append(out, '\t')
			case '\\', '"':
				out = append(out, inner[i])
			default:
				out = append(out, inner[i])
			}
			continue
		}
		out = append(out, c)
	}
	return string(out)
}
