import { Bilingual, Failed, Loading, Notice, Section, Stat, Stats } from '../components/ui'
import DataTable from '../components/DataTable'
import { useAsync } from '../lib/useAsync'
import { api, count, when, type Feed, type Json } from '../api'

export default function Pipeline() {
  const { data, error, retry } = useAsync('pipeline', api.pipeline)

  if (error) return <Failed what="the pipeline status" error={error} retry={retry} />
  if (!data) return <Loading what="pipeline status" />

  return (
    <>
      <h1 className="page-title">Data pipeline</h1>
      <p className="lede">
        The project downloads every chain's price, store and promotion files around the clock, then parses and publishes
        them. Here is how fresh each feed is.
      </p>
      <Stats>
        <Stat label="Pipeline" value={data.status} tone={data.status === 'healthy' ? 'good' : 'bad'} />
        <Stat label="Newest file" value={when(data.newest_file)} />
        <Stat label="Feeds updated within a day" value={count(data.counts['Fresh'] ?? 0)} />
        <Stat label="Feeds stale or empty" value={count((data.counts['Stale'] ?? 0) + (data.counts['No data'] ?? 0))} />
      </Stats>
      <Stats>
        <Stat label="Price rows held" value={count(data.totals.price_rows)} />
        <Stat label="Current shelf prices" value={count(data.totals.listings_now)} />
        <Stat label="Deal rows" value={count(data.totals.promo_rows)} />
        <Stat label="Stores covered" value={count(data.totals.stores)} />
      </Stats>
      {data.timeline_errors.map((e, i) => (
        <Notice key={`${e.en}-${i}`}>
          <Bilingual text={e} /> The status above is still current.
        </Notice>
      ))}
      {data.stale.length > 0 && (
        <Section title={`Stale feeds: no new file for over ${data.live_days} days`} note="Left out of the headline counts, comparisons and deals.">
          <DataTable<Json>
            label="Stale feeds"
            rows={data.stale}
            rowKey={(f, i) => `${String(f.banner)}-${i}`}
            columns={[
              { header: 'Feed', dir: 'auto', search: true, value: (f) => String(f.banner), render: (f) => String(f.banner) },
              { header: 'Days since newest file', num: true, value: (f) => (f.hours === null ? null : Number(f.hours)), render: (f) => (f.hours === null ? '—' : Math.round(Number(f.hours) / 24)) },
              { header: 'Newest file', value: (f) => String(f.last_update ?? ''), render: (f) => <span className="small">{when(f.last_update as string | null)}</span> },
              { header: 'Stores', num: true, value: (f) => Number(f.stores), render: (f) => count(Number(f.stores)) },
            ]}
          />
        </Section>
      )}
      <Section title="All feeds">
        <DataTable<Feed>
          label="All feeds"
          rows={data.feeds}
          rowKey={(f, i) => `${f.banner}-${i}`}
          columns={[
            { header: 'Feed', dir: 'auto', search: true, value: (f) => f.banner, render: (f) => f.banner },
            { header: 'Status', search: true, value: (f) => f.status, render: (f) => f.status },
            { header: 'Hours since newest file', num: true, value: (f) => f.hours, render: (f) => (f.hours === null ? '—' : f.hours.toFixed(1)) },
            { header: 'Newest file', value: (f) => f.last_update, render: (f) => <span className="small">{when(f.last_update)}</span> },
            { header: 'Stores', num: true, value: (f) => f.stores, render: (f) => count(f.stores) },
          ]}
        />
      </Section>
    </>
  )
}
