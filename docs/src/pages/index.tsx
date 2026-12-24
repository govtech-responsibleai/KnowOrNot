import React, {useState} from 'react';
import Layout from '@theme/Layout';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import useBaseUrl from '@docusaurus/useBaseUrl';

const BIBTEX = `@misc{foo2025knowornot,
  title={Know Or Not: a library for evaluating out-of-knowledge base robustness},
  author={Foo, Jessica and Prasad, Pradyumna Shyama and Khoo, Shaun},
  year={2025},
  eprint={2505.13545},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2505.13545}
}`;

const FEATURES = [
  {
    title: 'Generate questions from your documents',
    body: 'Extract atomic facts from your source text and turn them into diverse, verifiable question-answer pairs. No hand-written gold answers needed.',
  },
  {
    title: 'Simulate knowledge gaps',
    body: 'Leave-one-out and synthetic experiments remove or withhold the relevant fact, so the right behaviour is to abstain.',
  },
  {
    title: 'Compare retrieval strategies',
    body: 'Run the same questions with DIRECT, BASIC_RAG, LONG_IN_CONTEXT and HYDE_RAG, across prompts and models.',
  },
  {
    title: 'Bring any LLM',
    body: 'Use any provider supported by litellm, or your own OpenAI-compatible gateway, with separate clients for target and judge.',
  },
  {
    title: 'Custom evaluation criteria',
    body: 'Define your own LLM-judge specs for abstention, factuality, style or anything else your application needs.',
  },
  {
    title: 'Validate with humans',
    body: 'Sample responses for annotation, measure inter-annotator reliability and check how well the LLM judge agrees with people.',
  },
];

function CopyButton({text}: {text: string}) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="kon-copy"
      onClick={() => {
        navigator.clipboard.writeText(text).then(() => {
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        });
      }}>
      {copied ? 'Copied' : 'Copy'}
    </button>
  );
}

export default function Home(): React.JSX.Element {
  const {siteConfig} = useDocusaurusContext();
  const {PAPER_URL, BLOG_URL, GITHUB_URL} = siteConfig.customFields as Record<string, string>;
  const flow = useBaseUrl('/img/flow.png');

  return (
    <Layout title="KnowOrNot" description={siteConfig.tagline}>
      <header className="kon-hero">
        <div className="container">
          <p className="kon-eyebrow">Powered by GovTech Singapore</p>
          <h1 className="kon-title">Does your LLM know when it doesn&apos;t know?</h1>
          <p className="kon-lede">
            KnowOrNot is an open-source framework for building your own evaluation data and
            pipelines to test out-of-knowledge base robustness: whether LLMs recognise the
            boundaries of their knowledge and abstain instead of hallucinating.
          </p>
          <div className="kon-buttons">
            <Link className="button button--primary button--lg" href={PAPER_URL}>Paper</Link>
            <Link className="button button--secondary button--lg" href={BLOG_URL}>Blog</Link>
            <Link className="button button--secondary button--lg" href={GITHUB_URL}>GitHub</Link>
            <Link className="button button--secondary button--lg" to="/docs/getting-started/overview">
              Documentation
            </Link>
          </div>
        </div>
      </header>

      <main>
        <section id="overview" className="kon-section">
          <div className="container">
            <h2>How KnowOrNot works</h2>
            <p className="kon-sub">
              From a set of source documents to an evaluated, human-validated benchmark, in one
              pipeline.
            </p>
            <img className="kon-flow" src={flow} alt="KnowOrNot pipeline flow" />
            <ol className="kon-steps">
              <li><strong>Extract facts</strong> from your documents.</li>
              <li><strong>Generate questions</strong> and filter them for diversity.</li>
              <li><strong>Run experiments</strong> with prompts, retrieval strategies and models.</li>
              <li><strong>Evaluate responses</strong> with customisable LLM judges.</li>
              <li><strong>Validate</strong> the judges against human labels.</li>
            </ol>
          </div>
        </section>

        <section id="features" className="kon-section kon-alt">
          <div className="container">
            <h2>Key features</h2>
            <div className="kon-grid">
              {FEATURES.map((f) => (
                <div key={f.title} className="kon-card">
                  <h3>{f.title}</h3>
                  <p>{f.body}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

        <section id="citation" className="kon-section">
          <div className="container">
            <h2>Citation</h2>
            <p className="kon-sub">If you use KnowOrNot in your work, please cite our paper.</p>
            <div className="kon-bib">
              <CopyButton text={BIBTEX} />
              <pre><code>{BIBTEX}</code></pre>
            </div>
          </div>
        </section>
      </main>
    </Layout>
  );
}
