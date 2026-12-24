import '@fontsource-variable/inter';
import 'leaflet/dist/leaflet.css';
import '../style.css';

export const metadata = {
  title: 'PIA Explorer · PlaneQuery',
  description: 'Browse historical aircraft address changes, flights and owner records.',
  robots: { index: false, follow: false },
};

export default function Layout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
