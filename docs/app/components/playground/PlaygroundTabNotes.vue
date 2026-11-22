<template>
  <!-- The Notes tab of /playground: what the page runs, and where training and the sealed test set live instead. -->
  <div class="pg-notes">
    <section>
      <p>
        Each example runs its trained weights on the CPU in your browser. Write one input per line in
        <code>input.txt</code>, and the output changes. The model file is read-only: it shows the definition that the
        weights were trained from. The playground does not train and never runs <code>promote</code>.
      </p>
      <p>
        <NuxtLink to="/docs/start/status">Check project status</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Training on your machine</h2>
      <p>
        <code>loop</code> trains a model in Node, scores it on dev and logs each try. Change the model file there and
        train again.
      </p>
      <p>
        <NuxtLink to="/docs/build/train-and-tune#the-dev-tune-loop">Read Train and tune</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Sealed test set</h2>
      <p>
        The examples hold no <code>data/</code> folder, so no test data reaches the browser. Real model packages keep
        <code>data/test/</code> out of the tuning loop through the harness enforcement levels.
      </p>
      <p>
        <NuxtLink to="/docs/build/evaluate-and-promote#enforcement-levels">Read about enforcement levels</NuxtLink>
      </p>
    </section>
  </div>
</template>

<style scoped>
.pg-notes {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
  padding: 1rem 1.25rem;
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
  transition:
    color 150ms,
    text-decoration-color 150ms;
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
