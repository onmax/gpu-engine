<template>
  <!-- What the playground does not do, and where training and the sealed test set live instead. The phone intro and
  the Typecheck pane both show it. -->
  <div class="pg-notes">
    <section>
      <p>
        This playground typechecks the example files in your browser against gpu-engine's type declarations. It does not
        run <code>defineModel</code> or <code>plan</code>, does not train because the examples ship no datasets or
        generators, and never runs <code>promote</code>.
      </p>
      <p>
        <NuxtLink to="/docs/start/status">Check project status</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Training on your machine</h2>
      <p>
        All six CLI commands (<code>new</code>, <code>loop</code>, <code>promote</code>, <code>parity</code>,
        <code>doctor</code> and <code>inspect</code>) run locally in Node today. <code>loop</code> checks data splits,
        trains with int6 quantization-aware training, scores on dev and logs each try.
      </p>
      <p>
        <NuxtLink to="/docs/build/train-and-tune#the-dev-tune-loop">Read Train and tune</NuxtLink>
      </p>
    </section>

    <section>
      <h2>Sealed test set</h2>
      <p>
        The playground never runs <code>promote</code>, and none of its examples include a <code>data/</code> or
        <code>data/test/</code> directory. Because no test data is ever bundled into the browser, there is nothing to
        read, count or leak.
      </p>
      <p>
        Real model packages keep <code>data/test/</code> out of the tuning loop through the harness enforcement levels.
        A browser cannot hold a level 3 secret because anything delivered to a client can be inspected.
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
  letter-spacing: -0.01em;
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
