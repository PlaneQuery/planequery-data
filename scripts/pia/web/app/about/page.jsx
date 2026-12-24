import { summarizeMappings } from '../../model';
import { date, number } from '../format';
import SiteNav from '../SiteNav';
import { readSnapshot } from '../snapshot';
import './about.css';

export const metadata = {
  title: 'About',
  description: 'How FAAPIA.org matches privacy addresses to aircraft, the results and how to contribute.',
};

// Keep the totals in sync with /api/study when the snapshot is refreshed.
export const dynamic = 'force-dynamic';

async function Methods() {
  const data = JSON.parse(await readSnapshot());
  const results = summarizeMappings(data);
  return (
    <section>
      <div className="study-heading">
        <h2>Methods / Results</h2>
        <span>
          {date(data.first)} – {date(data.last)} UTC
        </span>
      </div>
      <dl className="study-totals">
        <div>
          <dt>PIAs observed</dt>
          <dd>{number(results.observed)}</dd>
        </div>
        <div>
          <dt>Matched PIAs</dt>
          <dd>{number(results.matched)}</dd>
        </div>
        <div>
          <dt>Real ICAOs</dt>
          <dd>{number(results.real)}</dd>
        </div>
        <div>
          <dt>Unresolved PIAs</dt>
          <dd>{number(results.unresolved)}</dd>
        </div>
      </dl>
      <p>
        We derive flights from ADSB.lol <span className="keep-together">ADS-B data</span>{' '}
        <ExternalLink href="https://github.com/PlaneQuery/planequery-data/tree/main/src/flights#readme">
          using an algorithm and neural network
        </ExternalLink>
        . We map PIA ICAO addresses to their real ICAO addresses using evidence such as recurring callsigns and flight history, along with a CP-SAT graph solver to determine the most likely matches. ChatGPT 6.3 Astra Ultra, running in Codex's persistent mode, spent 23 hours improving a hand-written CP-SAT graph architecture. The resulting system can identify {results.observed ? ((100 * results.matched) / results.observed).toFixed(2) + '%' : '—'} of PIA ICAO addresses with 99% accuracy, as validated against ground-truth mappings obtained from ground control and aircraft with poor operational security (OPSEC), such as those broadcasting their tail numbers as callsigns.
      </p>
      <dl className="methods">
        <div>
          <dt>{number(results.registrations)}</dt>
          <dd>
            <strong>Registrations.</strong> A callsign or flight plan revealed a tail number. We used it to
            look up the aircraft’s registered ICAO address.
          </dd>
        </div>
        <div>
          <dt>{number(results.histories)}</dt>
          <dd>
            <strong>Flight histories.</strong> We looked for arrivals under one address followed by departures
            from the same airport under another. We compared timing, routes and equipment to rule out
            unlikely matches.
          </dd>
        </div>
        <div>
          <dt>{number(results.sequences)}</dt>
          <dd>
            <strong>Address sequences.</strong> The solver linked flights in time order to find combinations
            of PIAs that filled gaps in one aircraft’s schedule without overlapping flights.
          </dd>
        </div>
        <div>
          <dt>{number(results.other)}</dt>
          <dd>
            <strong>Other evidence.</strong> We also checked for address changes in ADS-B transmissions,
            recurring callsigns, linked flight plans and registration changes.
          </dd>
        </div>
      </dl>
      <p>
        These matches are predictions. A match does not establish who was aboard. Open <strong>Evidence</strong>{' '}
        in the explorer to see why we linked two addresses or left a PIA unresolved.
      </p>
    </section>
  );
}

function ExternalLink({ href, children }) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  );
}

export default function About() {
  return (
    <div className="about-page">
      <header>
        <SiteNav about />
      </header>
      <main>
        <article>
          <Methods />
          <section>
            <h2>Credits</h2>
            <ul>
              <li>
                <ExternalLink href="https://www.researchgate.net/publication/351467550_Flying_in_Private_Mode_Understanding_and_Improving_the_Privacy_ICAO_Address_Program">
                  Michel &amp; Strohmeier (2021), <cite>Flying in Private Mode</cite>
                </ExternalLink>
                , for laying out the theoretical framework for the Graph Solver.
              </li>
              <li>
                <ExternalLink href="https://grndcntrl.net/">GroundControl/Jack Sweeney</ExternalLink> for
                providing invaluable ground-truth data for algorithm development and the{' '}
                <ExternalLink href="https://docs.google.com/spreadsheets/d/1SsdEMEs-ACQem2l1mox-hzlw8-bG1_rEKNYPP3bfpfg/edit?pli=1&gid=1440833509#gid=1440833509">
                  operator database
                </ExternalLink>
                .
              </li>
              <li>
                <ExternalLink href="https://adsb.lol/">ADSB.lol</ExternalLink>, for{' '}
                <span className="keep-together">ADS-B data</span>.
              </li>
            </ul>
          </section>
          <section>
            <h2>Justification</h2>
            <p>
              Modifying a car’s license plate is illegal. With the introduction of the{' '}
              <ExternalLink href="https://www.faa.gov/air_traffic/technology/equipadsb/privacy">
                FAA Privacy ICAO Address Program (PIA)
              </ExternalLink>{' '}
              in 2019, modifying an aircraft’s equivalent of a license plate became legal, allowing aircraft
              to fly anonymously.
            </p>
            <p>
              Identifying aircraft has value. Aircraft can be used for nefarious activities (see{' '}
              <ExternalLink href="https://en.wikipedia.org/wiki/Lolita_Express">Lolita Express</ExternalLink>
              ). Aircraft flying overhead can be intrusive and/or annoying. With the proliferation of delivery
              drones and eVTOL aircraft, knowing who is flying over your house will become increasingly
              important.
            </p>
            <h3>Examples:</h3>
            <ul>
              <li>
                <ExternalLink href="https://www.reddit.com/r/ADSB/comments/bijgeq/i_need_a_favour_please/">
                  https://www.reddit.com/r/ADSB/comments/bijgeq/i_need_a_favour_please/
                </ExternalLink>
              </li>
              <li>
                <ExternalLink href="https://www.reddit.com/r/drones/comments/1vvsy6i/i_logged_every_delivery_drone_over_my_house_for/">
                  https://www.reddit.com/r/drones/comments/1vvsy6i/i_logged_every_delivery_drone_over_my_house_for/
                </ExternalLink>
              </li>
            </ul>
            <p>
              General aviation, including private jets and the PIA program, is subsidized by fees paid by
              commercial airline passengers (
              <ExternalLink href="https://www.gao.gov/assets/gao-07-773r.pdf#page=4">
                United States GAO report
              </ExternalLink>
              ;{' '}
              <ExternalLink href="https://chatgpt.com/share/6a909523-031c-83ea-bab3-eff944281c31">
                ChatGPT
              </ExternalLink>
              ). It is not in the interest of the general public for a small number of aircraft to hide their
              identities.
            </p>
          </section>
          <section>
            <h2>Contributors</h2>
            <ul>
              <li>
                <ExternalLink href="https://github.com/PlaneQuery/planequery-data/issues">
                  Open a GitHub issue
                </ExternalLink>{' '}
                with evidence of a PIA mapping, or report any mapping you believe is incorrect.
              </li>
              <li>
                Looking for an Operations Research problem? Help improve the graph solver and/or the ADS-B →
                flights algorithm.
              </li>
              <li>
                Improve the UI, with the goal of eventually merging the ADS-B → flights algorithm and PIA
                functionality into{' '}
                <ExternalLink href="https://github.com/wiedehopf/tar1090">tar1090</ExternalLink>/
                <ExternalLink href="https://github.com/wiedehopf/readsb">readsb</ExternalLink>.
              </li>
            </ul>
            <p>
              All code is{' '}
              <ExternalLink href="https://github.com/PlaneQuery/planequery-data">open source</ExternalLink>.
            </p>
          </section>
        </article>
      </main>
    </div>
  );
}
