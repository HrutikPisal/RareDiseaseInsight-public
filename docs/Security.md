# RareDiseaseInsight — Security

## Secrets

- Store keys in `.env` / host secrets only
- `*_api_key.txt` is gitignored — never force-add
- Rotate any key that was ever placed in the working tree

## Medical / safety

- Outputs must remain **citation-grounded** where possible
- Surface disclaimers: not a diagnosis; clinician oversight required
- Do not send PHI to third-party LLMs without consent & BAA review

## Data

| Asset | Risk |
|-------|------|
| HTML archive / embeddings | May contain scraped medical text — access control |
| User queries | Potentially sensitive health info — minimize logs |

## Recommendations

1. Redact identifiers before logging prompts
2. Rate-limit public endpoints
3. Separate research vs production API keys
