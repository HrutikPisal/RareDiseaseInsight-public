import type { Metadata } from "next";
import { Inter, Source_Serif_4, IBM_Plex_Mono } from "next/font/google";
import RailNav from "@/components/RailNav";
import "./globals.css";

const sans = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-body",
});

const serif = Source_Serif_4({
  subsets: ["latin"],
  weight: ["400", "600", "700"],
  variable: "--font-display",
});

const mono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
});

export const metadata: Metadata = {
  title: "RareDiseaseInsight",
  description: "Multi-Agent AI System for Rare Disease Research",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body
        className={`${sans.variable} ${serif.variable} ${mono.variable} font-body min-h-screen text-ink`}
      >
        <div className="flex flex-col md:grid md:grid-cols-[76px_1fr] min-h-screen">
          <RailNav />
          <div className="min-w-0">{children}</div>
        </div>
      </body>
    </html>
  );
}
