import type { ReactNode } from 'react'
import { EmptyState, ErrorNotice, LoadingBlock } from './ui'

type Props = {
  state: { loading: boolean; error?: string; retry: () => void }
  label: string
  empty?: boolean
  placeholder?: ReactNode
  children?: ReactNode
}

export default function DataView({ state, label, empty, placeholder, children }: Props) {
  if (state.loading) return <LoadingBlock label={label} />
  if (state.error) return <ErrorNotice message={state.error} retry={state.retry} />
  if (empty) return placeholder ?? <EmptyState title="No data available" description="Try another selection." />
  return <>{children}</>
}
