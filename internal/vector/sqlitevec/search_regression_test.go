//go:build fts5 && sqlite_vec

package sqlitevec

import (
	"context"
	"fmt"
	"math"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.kenn.io/msgvault/internal/store"
	"go.kenn.io/msgvault/internal/testutil"
	"go.kenn.io/msgvault/internal/vector"
)

// TestSearchExactScopedChatBeyondVec0KNNLimit reproduces the selective-source
// failure where an archived chat source sits outside the global top-4096
// vectors across the full archive. With v.embedding_id IN (...) pushed down
// into vec0, scoped exact search and stored-vector lookup succeed at limits 1
// and 5 both with and without an accelerator and during concurrent indexing.
func TestSearchExactScopedChatBeyondVec0KNNLimit(t *testing.T) {
	testutil.SkipIfPostgres(t, "SQLite vector regression requires SQLite")
	const (
		totalMessages = 5_200
		chatMessages  = 600
		dimension     = 8
	)
	ctx := t.Context()
	root := t.TempDir()
	mainPath := filepath.Join(root, "main.db")
	st, err := store.OpenForTest(ctx, mainPath)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, st.Close()) })
	require.NoError(t, st.InitSchema())

	_, err = st.DB().ExecContext(ctx, `INSERT INTO sources (id, source_type, identifier)
		VALUES (1, 'gmail', 'mail@example.test'), (2, 'whatsapp', 'chat@example.test')`)
	require.NoError(t, err)
	_, err = st.DB().ExecContext(ctx, `INSERT INTO conversations (id, source_id, source_conversation_id, conversation_type)
		VALUES (1, 1, 'email-thread', 'email'), (2, 2, 'chat-room', 'chat')`)
	require.NoError(t, err)
	_, err = st.DB().ExecContext(ctx, fmt.Sprintf(`WITH RECURSIVE ids(id) AS (
		SELECT 1 UNION ALL SELECT id + 1 FROM ids WHERE id < %d
	) INSERT INTO messages (id, source_id, source_message_id, conversation_id, subject, message_type)
		SELECT id, CASE WHEN id <= %d THEN 2 ELSE 1 END, 'msg-' || id,
		       CASE WHEN id <= %d THEN 2 ELSE 1 END, 'Subject ' || id,
		       CASE WHEN id <= %d THEN 'chat' ELSE 'email' END
		FROM ids`, totalMessages, chatMessages, chatMessages, chatMessages))
	require.NoError(t, err)

	backend, err := Open(ctx, Options{
		Path:      filepath.Join(root, "vectors.db"),
		MainPath:  mainPath,
		MainDB:    st.DB(),
		Dimension: dimension,
	})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, backend.Close()) })

	gen, err := backend.CreateGeneration(ctx, "test-model", dimension, "test-model:8")
	require.NoError(t, err)

	makeVec := func(id int64) []float32 {
		v := make([]float32, dimension)
		if id <= chatMessages {
			// Place chat vectors near axis 1, orthogonal to axis 0.
			v[1] = 1
			v[2] = float32(id) / float32(chatMessages)
		} else {
			// Place all >4,600 email vectors near axis 0 so they fill vec0's
			// global top-4096 for an axis-0 query.
			v[0] = 1
			v[2] = float32(id-chatMessages) / float32(totalMessages-chatMessages)
		}
		var norm float64
		for _, x := range v {
			norm += float64(x) * float64(x)
		}
		scale := float32(1 / math.Sqrt(norm))
		for i := range v {
			v[i] *= scale
		}
		return v
	}

	for start := int64(1); start <= totalMessages; start += 1000 {
		end := min(start+999, int64(totalMessages))
		chunks := make([]vector.Chunk, 0, end-start+1)
		for id := start; id <= end; id++ {
			chunks = append(chunks, vector.Chunk{MessageID: id, Vector: makeVec(id)})
		}
		require.NoError(t, backend.Upsert(ctx, gen, chunks))
	}
	require.NoError(t, backend.ActivateGeneration(ctx, gen, true))

	queryAxis0 := unitVec(dimension, 0)
	chatFilter := vector.Filter{SourceIDs: []int64{2}}

	assertSearch := func(t *testing.T, wantUnscopedAccel, wantScopedAccel string) {
		t.Helper()
		for _, limit := range []int{1, 5} {
			hits, meta, err := backend.SearchWithMetadata(ctx, gen, queryAxis0, limit, vector.Filter{})
			require.NoError(t, err, "unscoped limit=%d", limit)
			require.Len(t, hits, limit)
			assert.Equal(t, wantUnscopedAccel, meta.Accelerator)

			hits, meta, err = backend.SearchWithMetadata(ctx, gen, queryAxis0, limit, chatFilter)
			require.NoError(t, err, "scoped limit=%d", limit)
			require.Len(t, hits, limit)
			assert.Equal(t, wantScopedAccel, meta.Accelerator)
			for _, hit := range hits {
				assert.LessOrEqual(t, hit.MessageID, int64(chatMessages), "scoped hit must belong to chat source")
			}

			seed, err := backend.LoadVector(ctx, 1)
			require.NoError(t, err)
			similarHits, meta, err := backend.SearchWithMetadata(ctx, gen, seed, limit+1, chatFilter)
			require.NoError(t, err, "stored-vector scoped limit=%d", limit)
			require.Len(t, similarHits, limit+1)
			assert.Equal(t, wantScopedAccel, meta.Accelerator)
		}
	}

	t.Run("exact without accelerator", func(t *testing.T) {
		assertSearch(t, "exact", "exact")
	})

	// Build and publish a real trained Vec1 accelerator.
	plan, err := backend.PrepareAccelerator(ctx, gen, OptimizeOptions{Threads: 1})
	require.NoError(t, err)
	require.True(t, plan.Applicable)
	require.NoError(t, RunAcceleratorWorker(ctx, backend.path, gen, 1))
	_, err = backend.PublishAccelerator(ctx, gen)
	require.NoError(t, err)

	t.Run("accelerated exact-filter below threshold", func(t *testing.T) {
		assertSearch(t, acceleratorKind, "exact-filter")
	})

	t.Run("accelerated ANN above exact-filter threshold", func(t *testing.T) {
		prevThreshold := backend.exactFilterVectorThreshold
		backend.exactFilterVectorThreshold = 100
		t.Cleanup(func() { backend.exactFilterVectorThreshold = prevThreshold })
		queryAxis1 := unitVec(dimension, 1)
		for _, limit := range []int{1, 5} {
			hits, meta, err := backend.SearchWithMetadata(ctx, gen, queryAxis0, limit, vector.Filter{})
			require.NoError(t, err, "unscoped limit=%d", limit)
			require.Len(t, hits, limit)
			assert.Equal(t, acceleratorKind, meta.Accelerator)

			hits, meta, err = backend.SearchWithMetadata(ctx, gen, queryAxis1, limit, chatFilter)
			require.NoError(t, err, "scoped chat query limit=%d", limit)
			require.Len(t, hits, limit)
			assert.Equal(t, acceleratorKind, meta.Accelerator)
			for _, hit := range hits {
				assert.LessOrEqual(t, hit.MessageID, int64(chatMessages))
			}

			// Stored-vector lookup from the chat source scoped to the chat source.
			seed, err := backend.LoadVector(ctx, 1)
			require.NoError(t, err)
			similarHits, meta, err := backend.SearchWithMetadata(ctx, gen, seed, limit+1, chatFilter)
			require.NoError(t, err, "stored-vector scoped limit=%d", limit)
			require.Len(t, similarHits, limit+1)
			assert.Equal(t, acceleratorKind, meta.Accelerator)
		}
	})

	t.Run("concurrent indexing during search and seed lookup", func(t *testing.T) {
		// Insert extra messages in main.db for the concurrent embed writer.
		const extra = 64
		for i := 1; i <= extra; i++ {
			id := int64(totalMessages + i)
			_, err := st.DB().ExecContext(ctx,
				`INSERT INTO messages (id, source_id, source_message_id, conversation_id, subject, message_type)
				 VALUES (?, 2, ?, 2, 'Live chat', 'chat')`, id, fmt.Sprintf("live-%d", id))
			require.NoError(t, err)
		}

		writerDone := make(chan error, 1)
		go func() {
			for i := 1; i <= extra; i += 8 {
				batch := make([]vector.Chunk, 0, 8)
				for j := i; j < i+8 && j <= extra; j++ {
					id := int64(totalMessages + j)
					batch = append(batch, vector.Chunk{MessageID: id, Vector: unitVec(dimension, 1)})
				}
				if err := backend.Upsert(ctx, gen, batch); err != nil {
					writerDone <- err
					return
				}
			}
			writerDone <- nil
		}()

		var wg sync.WaitGroup
		readErrs := make(chan error, 20)
		for range 4 {
			wg.Go(func() {
				for range 5 {
					if _, err := backend.LoadVector(ctx, 1); err != nil {
						readErrs <- err
						return
					}
					if _, _, err := backend.SearchWithMetadata(ctx, gen, queryAxis0, 5, chatFilter); err != nil {
						readErrs <- err
						return
					}
					if _, _, err := backend.SearchWithMetadata(ctx, gen, queryAxis0, 5, vector.Filter{}); err != nil {
						readErrs <- err
						return
					}
				}
			})
		}
		wg.Wait()
		close(readErrs)
		require.NoError(t, <-writerDone)
		for err := range readErrs {
			require.NoError(t, err)
		}
	})
}

func TestSearchWithMetadataPreservesDeadlineError(t *testing.T) {
	backend, generationID, _ := openAcceleratedSearchBackend(t, 4, 4, Options{})
	require.NoError(t, backend.Upsert(t.Context(), generationID, []vector.Chunk{
		{MessageID: 1, Vector: unitVec(4, 0)},
		{MessageID: 2, Vector: unitVec(4, 1)},
	}))

	expiredCtx, cancel := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
	defer cancel()

	_, meta, err := backend.SearchWithMetadata(expiredCtx, generationID, unitVec(4, 0), 2, vector.Filter{})
	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Empty(t, meta.Accelerator, "deadline before accelerator check returns without falling back")

	installReadyFlatAccelerator(t, backend, generationID, 4)
	_, _, err = backend.SearchWithMetadata(expiredCtx, generationID, unitVec(4, 0), 2, vector.Filter{SourceIDs: []int64{1}})
	require.ErrorIs(t, err, context.DeadlineExceeded)

	_, err = backend.LoadVector(expiredCtx, 1)
	require.ErrorIs(t, err, context.DeadlineExceeded)
}
