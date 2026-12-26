import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "IN-EQ Terminal — NSE/BSE Workstation",
  description: "India-only quantitative trading workstation connected to Zerodha Kite Connect",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="bg-[#0B0E11] text-gray-200 antialiased">{children}</body>
    </html>
  );
}
