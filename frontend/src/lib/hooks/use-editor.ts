import { useMutationState, type MutationKey, type QueryClient, type QueryKey } from '@tanstack/react-query'

// What the editors of notes and transformations have in common: one dialog stays on the page
// and is opened for one after the other, also while the one before is still being saved.

/** Gives what was just saved to the editor, which loads it at every opening and not again while somebody writes. */
export function showSaved<T extends { updated: string }>(queryClient: QueryClient, queryKey: QueryKey, saved: T) {
  const loaded = queryClient.getQueryData<T>(queryKey)
  if (!loaded) {
    // An editor that is loading starts again: the text on its way can be from before the save.
    queryClient.resetQueries({ queryKey })
  } else if (loaded.updated < saved.updated) {
    // An open editor gets the answer, unless it has a newer text: this answer can be a late one.
    queryClient.setQueryData(queryKey, saved)
  }
}

/** Whether what has this id is being saved, no matter from which window: it can be closed by now. */
export function useIsSaving(mutationKey: MutationKey, id?: string) {
  const ids = useMutationState({
    filters: { mutationKey, status: 'pending' },
    select: (mutation) => (mutation.state.variables as { id: string }).id,
  })
  return ids.some((saving) => saving === id)
}
