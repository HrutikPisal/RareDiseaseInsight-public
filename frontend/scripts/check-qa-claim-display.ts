import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  isMeaningfulClaim,
  normalizeClaimText,
  pickClaimExamples,
  formatClaimPreview,
} from "../src/utils/verificationClaimDisplay";

const fixturesPath = resolve(
  __dirname,
  "../../eval/fixtures/qa_unsupported_claims_samples.json"
);
const fixtures = JSON.parse(readFileSync(fixturesPath, "utf8")) as {
  samples: { raw: string; expected_meaningful: boolean }[];
};

for (const { raw, expected_meaningful } of fixtures.samples) {
  const got = isMeaningfulClaim(raw);
  if (got !== expected_meaningful) {
    console.error("FAIL", { raw, expected_meaningful, got, norm: normalizeClaimText(raw) });
    process.exit(1);
  }
}

const picked = pickClaimExamples(
  [
    "-",
    "…",
    "- Enzyme replacement therapy is standard for Fabry disease.",
    "Patients with Fabry disease may develop progressive renal impairment requiring monitoring.",
  ],
  2
);
if (picked.length !== 2 || picked.some((p) => p === "…" || p === "-")) {
  console.error("pickClaimExamples fail", picked);
  process.exit(1);
}

const long =
  "This is a sufficiently long claim about Fabry disease pathology and clinical monitoring that should truncate on word boundaries only.";
const prev = formatClaimPreview(long, 60);
if (!prev.endsWith("…") || prev.includes("pathology and clinical")) {
  console.error("formatClaimPreview fail", prev);
  process.exit(1);
}

console.log("ok");
