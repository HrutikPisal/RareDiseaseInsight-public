import { formatApiErrorDetail } from "../src/services/apiErrors";

const blocked = formatApiErrorDetail({ detail: "Request blocked: injection" });
const validation = formatApiErrorDetail({
  detail: [{ msg: "Value error, question must not be empty" }],
});

if (!blocked.includes("injection")) {
  console.error("blocked fail", blocked);
  process.exit(1);
}
if (!validation.includes("question must not be empty")) {
  console.error("validation fail", validation);
  process.exit(1);
}
console.log("ok");
