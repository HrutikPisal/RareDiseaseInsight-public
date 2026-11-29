import Link from "next/link";
import { TopBar, View, Hero } from "@/components/ui";

export default function NotFound() {
  return (
    <>
      <TopBar title="Not found" subtitle="404" />
      <View>
        <Hero
          title="Page not found"
          lede="That route is not part of RareDiseaseInsight. Use the links below to get back to the app."
        />
        <div className="mt-8 flex flex-wrap gap-3 text-sm">
          <Link
            href="/"
            className="px-4 py-2 rounded-lg bg-ink text-white font-medium hover:bg-[#26324a]"
          >
            Ask a question
          </Link>
          <Link
            href="/trials"
            className="px-4 py-2 rounded-lg border border-line text-ink hover:border-accent"
          >
            Trials
          </Link>
          <Link
            href="/status"
            className="px-4 py-2 rounded-lg border border-line text-ink hover:border-accent"
          >
            System status
          </Link>
        </div>
      </View>
    </>
  );
}
