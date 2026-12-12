import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  devIndicators: false,
  // Security-advisory policy for `next upgrade --agent`. Reminders stay on but
  // route through the agent workflow instead of an interactive prompt, so
  // `next dev`/`next build` are not blocked waiting for terminal input.
  experimental: {
    agentUpgrade: "security",
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
