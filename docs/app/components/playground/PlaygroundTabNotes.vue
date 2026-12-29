<template>
  <!-- The Notes tab of /playground: what the page runs, and where training and the sealed test set live instead. -->
  <div class="pg-notes">
    <section>
      <h2>Try your own input</h2>
      <p>
        Edit <code>input.txt</code> to run the model on your browser’s CPU. Put each recipe instruction or search query
        on its own line. Output updates as you type.
      </p>
      <p>
        Recipe quantities labels each token as <code>amount</code>, <code>unit</code> or <code>other</code>. Command
        search ranks up to three matches from <code>table.jsonl</code>. Higher scores rank first.
      </p>
      <p>
        <NuxtLink to="/docs/start/status">Check project status</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Training on your machine</h2>
      <p>
        The model file is read-only here. To change the model, edit its definition locally and run <code>loop</code> in
        Node. It trains on the training set and scores the model on the development set. The playground never trains or
        runs <code>promote</code>.
      </p>
      <p>
        <NuxtLink to="/docs/build/train-and-tune#the-dev-tune-loop">Train and tune a model</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Sealed test set</h2>
      <p>
        The browser receives no test data. The tuning loop can check file hashes but never reads test examples. Seal the
        test set to protect it against direct reads.
      </p>
      <p>
        <NuxtLink to="/docs/build/evaluate-and-promote#enforcement-levels"
          >How the harness protects the test set</NuxtLink
        >
      </p>
    </section>
  </div>
</template>

<style scoped>
.pg-notes {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
  padding: 1rem clamp(0.75rem, 3vw, 1.25rem);
  overflow-wrap: anywhere;
  color: var(--ui-text-muted);
  font-size: 0.875rem;
  line-height: 1.6;
}

.pg-notes section {
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.pg-notes h2 {
  margin: 0;
  color: var(--ui-text-highlighted);
  font-size: 0.875rem;
  font-weight: 600;
}

.pg-notes p {
  margin: 0;
}

.pg-notes a {
  color: var(--ui-text-highlighted);
  font-weight: 500;
  text-decoration: underline;
  text-decoration-color: color-mix(in oklab, var(--ui-primary) 50%, transparent);
  text-underline-offset: 0.2em;
}

.pg-notes a:hover {
  color: var(--ui-primary);
  text-decoration-color: currentColor;
}

.pg-notes code {
  color: var(--ui-text-toned);
  font-family: var(--font-mono);
  font-size: 0.8125rem;
}
</style>
