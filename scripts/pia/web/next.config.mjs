import { hostname, networkInterfaces } from 'node:os';

const config = {
  devIndicators: false,
  poweredByHeader: false,
  // Allow development assets and live reload through this server's own network names.
  allowedDevOrigins: [
    hostname().toLowerCase(),
    ...Object.values(networkInterfaces())
      .flat()
      .filter((entry) => entry.family === 'IPv4')
      .map((entry) => entry.address),
  ],
};
export default config;
