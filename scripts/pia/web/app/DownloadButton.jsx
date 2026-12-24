'use client';

import { useId, useRef, useState } from 'react';
import { Download } from 'lucide-react';
import { compareGroups, makeStudy } from '../model';
import Dialog from './Dialog';
import { download } from './download';
import { date, units } from './format';

// About has no active filters or aircraft. Load the full study only on demand.
export function StudyDownloads({ studyUrl }) {
  const [study, setStudy] = useState(null);
  const [status, setStatus] = useState('idle');

  async function load() {
    if (study || status === 'loading') return;
    setStatus('loading');
    try {
      const response = await fetch(studyUrl);
      if (!response.ok) throw new Error('Study unavailable');
      const full = makeStudy(await response.json());
      full.groups.sort(compareGroups);
      setStudy(full);
      setStatus('ready');
    } catch {
      setStatus('failed');
    }
  }

  return (
    <DownloadButton onOpen={load} study={study}>
      {status === 'failed' ? (
        <p role="alert">
          Study unavailable. <button onClick={load}>Retry</button>
        </p>
      ) : (
        <p role="status">Loading study…</p>
      )}
    </DownloadButton>
  );
}

function DownloadOptions({ study, groups = study.groups, current, year, close }) {
  const rows = [
    ['addresses', 'PIA results', groups.reduce((n, g) => n + g.pias.length, 0)],
    ['all-flights', 'All flights', groups.reduce((n, g) => n + g.total, 0)],
    ['handoffs', 'Inferred handoffs', groups.reduce((n, g) => n + g.events.length, 0)],
    [
      'owners',
      'Owner records',
      groups.reduce((n, g) => n + g.owners.reports.length + g.owners.records.length, 0),
    ],
    [
      'associations',
      'Associations and sources',
      groups.reduce((n, g) => n + g.owners.associations.reduce((m, a) => m + a.sources.length, 0), 0),
    ],
  ];
  if (current) rows.push(['flights', 'Flights for ' + current.id, current.total]);

  return (
    <>
      <p>
        {date(study.start)} – {date(study.end - 1)} UTC
        <br />
        {current ? 'Filtered groups' : 'Full study'} · CSV
      </p>
      <div className="download-options">
        {rows
          .filter(([, , count]) => count)
          .map(([type, label, count]) => (
            <button
              key={type}
              onClick={() => {
                download(type, groups, current, study, year);
                close();
              }}
            >
              <Download />
              {label}
              <span>{units(count, 'row')}</span>
            </button>
          ))}
      </div>
    </>
  );
}

export default function DownloadButton({ disabled, onOpen, study, groups, current, year, children }) {
  const dialog = useRef(null);
  const title = useId();
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        className="primary download-button"
        aria-label="Download Data"
        title="Download Data"
        aria-haspopup="dialog"
        disabled={disabled}
        onClick={() => {
          dialog.current.showModal();
          setOpen(true);
          onOpen?.();
        }}
      >
        <Download />
        <span>Download Data</span>
      </button>
      <Dialog ref={dialog} className="downloads" aria-labelledby={title} onClose={() => setOpen(false)}>
        <h2 id={title}>Download Data</h2>
        {open && study ? (
          <DownloadOptions
            study={study}
            groups={groups}
            current={current}
            year={year}
            close={() => dialog.current.close()}
          />
        ) : (
          children
        )}
      </Dialog>
    </>
  );
}
