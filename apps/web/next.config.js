/** @type {import('next').NextConfig} */
const nextConfig = {
  async rewrites() {
    return [
      { source: "/api/:path*", destination: "http://localhost:8000/api/:path*" },
      { source: "/data/demo/:path*", destination: "http://localhost:8000/data/demo/:path*" },
      { source: "/docs", destination: "http://localhost:8000/docs" },
      { source: "/openapi.json", destination: "http://localhost:8000/openapi.json" },
    ];
  },
};
module.exports = nextConfig;
