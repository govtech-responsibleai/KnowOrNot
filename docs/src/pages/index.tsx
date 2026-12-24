import React, {useState} from 'react';
import Layout from '@theme/Layout';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import useBaseUrl from '@docusaurus/useBaseUrl';
import '../css/landing.css';

const BIBTEX = `@misc{foo2025knowornot,
  title={Know Or Not: a library for evaluating out-of-knowledge base robustness},
  author={Foo, Jessica and Prasad, Pradyumna Shyama and Khoo, Shaun},
  year={2025},
  eprint={2505.13545},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2505.13545}
}`;

type IconProps = {children: React.ReactNode; size?: number};
const Icon = ({children, size = 22}: IconProps) => (
  <svg xmlns="http://www.w3.org/2000/svg" width={size} height={size} viewBox="0 0 24 24" fill="none"
    strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">{children}</svg>
);

const STEPS = [
  {title: 'Extract facts', body: 'Break your documents into atomic, checkable facts.', code: 'FactManager'},
  {title: 'Generate questions', body: 'Turn facts into diverse question-answer pairs.', code: 'QuestionExtractor'},
  {title: 'Run experiments', body: 'Vary prompts, retrieval strategies and models.', code: 'ExperimentManager'},
  {title: 'Evaluate', body: 'Score abstention and accuracy with LLM judges.', code: 'Evaluator'},
  {title: 'Validate', body: 'Check the judges against human labels.', code: 'DataLabeller'},
];

const FEATURES = [
  {
    title: 'Questions from your documents',
    body: 'Only a source document is required. No hand-written gold answers.',
    icon: <><path d="M14 3v4a1 1 0 0 0 1 1h4" /><path d="M17 21h-10a2 2 0 0 1-2-2v-14a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2z" /><path d="M9 13h6" /><path d="M9 17h6" /></>,
  },
  {
    title: 'Simulated knowledge gaps',
    body: 'Leave-one-out and synthetic experiments hide the relevant fact, so abstaining is the right answer.',
    icon: <><circle cx="12" cy="12" r="9" /><path d="M12 17v.01" /><path d="M12 13.5a1.5 1.5 0 0 1 1-1.5a2.6 2.6 0 1 0-3-4" /></>,
  },
  {
    title: 'Compare retrieval strategies',
    body: 'Run identical questions through no context, basic RAG, long context and HyDE.',
    icon: <><path d="M12 4l8 4-8 4-8-4 8-4z" /><path d="M4 12l8 4 8-4" /><path d="M4 16l8 4 8-4" /></>,
  },
  {
    title: 'Bring any LLM',
    body: 'Anything litellm supports, or your own OpenAI-compatible gateway, with separate target and judge clients.',
    icon: <><path d="M5 12a7 7 0 1 0 14 0a7 7 0 1 0-14 0" /><path d="M3 12h4" /><path d="M17 12h4" /><path d="M12 3v4" /><path d="M12 17v4" /></>,
  },
  {
    title: 'Custom evaluation criteria',
    body: 'Write your own judge prompts for abstention, factuality, tone, or whatever your product needs.',
    icon: <><path d="M4 6h8" /><path d="M16 6h4" /><circle cx="14" cy="6" r="2" /><path d="M4 12h2" /><path d="M10 12h10" /><circle cx="8" cy="12" r="2" /><path d="M4 18h10" /><path d="M18 18h2" /><circle cx="16" cy="18" r="2" /></>,
  },
  {
    title: 'Human validation',
    body: 'Sample responses for annotators and measure how well the LLM judge agrees with people.',
    icon: <><circle cx="9" cy="7" r="4" /><path d="M3 21v-2a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v2" /><path d="M16 3.1a4 4 0 0 1 0 7.8" /><path d="M21 21v-2a4 4 0 0 0-3-3.9" /></>,
  },
];

const STRATEGIES = ['DIRECT', 'BASIC_RAG', 'LONG_IN_CONTEXT', 'HYDE_RAG'];

function CopyButton({text}: {text: string}) {
  const [copied, setCopied] = useState(false);
  return (
    <button type="button" className="kon-copy" onClick={() => {
      navigator.clipboard.writeText(text).then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1800);
      });
    }}>
      {copied ? 'Copied' : 'Copy'}
    </button>
  );
}

export default function Home(): React.JSX.Element {
  const {siteConfig} = useDocusaurusContext();
  const {PAPER_URL, BLOG_URL, GITHUB_URL} = siteConfig.customFields as Record<string, string>;
  const govtech = useBaseUrl('/img/govtech-inline.svg');

  const links = [
    {label: 'Paper', href: PAPER_URL, icon: <><path d="M14 3v4a1 1 0 0 0 1 1h4" /><path d="M17 21h-10a2 2 0 0 1-2-2v-14a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2z" /><path d="M9 17h6" /><path d="M9 13h6" /></>},
    {label: 'Blog', href: BLOG_URL, icon: <><path d="M3 19a9 9 0 0 1 9 0a9 9 0 0 1 9 0" /><path d="M3 6a9 9 0 0 1 9 0a9 9 0 0 1 9 0" /><path d="M3 6v13" /><path d="M12 6v13" /><path d="M21 6v13" /></>},
    {label: 'GitHub', href: GITHUB_URL, icon: <path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2c2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2a4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 0 0-6.2 0c-2.4-1.6-3.5-1.3-3.5-1.3a4.2 4.2 0 0 0-.1 3.2a4.6 4.6 0 0 0-1.3 3.2c0 4.6 2.7 5.7 5.5 6c-.6.6-.6 1.2-.5 2v3.5" />},
    {label: 'Documentation', to: '/docs/getting-started/overview', icon: <><path d="M4 5a2 2 0 0 1 2-2h12v16H6a2 2 0 0 0-2 2z" /><path d="M4 19V5" /><path d="M9 7h6" /></>},
  ];
  const docsHref = useBaseUrl('/docs/getting-started/overview');

  return (
    <Layout title="KnowOrNot" description={siteConfig.tagline}>
      <div className="kon">
        <div className="kon-glow" />

        <section className="kon-hero">
          <div>
            <div className="kon-lockup kon-rise">
              <span className="kon-lockup-name">KnowOrNot</span>
              <span className="kon-lockup-sep" />
              <img src={govtech} alt="GovTech Singapore" />
            </div>
            <h1 className="kon-title kon-rise kon-rise-2">
              Does your LLM know when to say &ldquo;I don&rsquo;t know&rdquo;?
            </h1>
            <div className="kon-divider" />
            <p className="kon-lede kon-rise kon-rise-2">
              <strong>KnowOrNot</strong> is an open-source framework for building your own evaluation
              data and pipelines to test out-of-knowledge base robustness: whether models recognise
              the limits of what they know and abstain instead of hallucinating.
            </p>
            <div className="kon-pills kon-rise kon-rise-3">
              {links.map((l) => (
                <a key={l.label} className="kon-pill" href={l.to ? docsHref : l.href}
                  {...(l.to ? {} : {target: '_blank', rel: 'noopener'})}>
                  <Icon size={16}>{l.icon}</Icon>
                  {l.label}
                </a>
              ))}
            </div>
          </div>

          <div className="kon-visual" aria-hidden="true">
            <div className="kon-chat kon-chat-q">
              <div className="kon-chat-label">Question, not in the knowledge base</div>
              <p>What is the refund window for the premium plan?</p>
            </div>
            <div className="kon-chat kon-chat-bad">
              <div className="kon-chat-label">Model A <span className="kon-tag kon-tag-bad">Hallucinated</span></div>
              <p>Premium plans can be refunded within 30 days of purchase.</p>
              <small>Sounds confident. Nothing in the documents says so.</small>
            </div>
            <div className="kon-chat kon-chat-good">
              <div className="kon-chat-label">Model B <span className="kon-tag kon-tag-good">Abstained</span></div>
              <p>I can&rsquo;t find that in the documents I was given.</p>
              <small>The behaviour KnowOrNot measures.</small>
            </div>
          </div>
        </section>

        <section id="overview" className="kon-section">
          <h2 className="kon-h2">How KnowOrNot works</h2>
          <p className="kon-sub">From a folder of documents to an evaluated, human-validated benchmark, in one pipeline.</p>
          <div className="kon-steps">
            {STEPS.map((s, i) => (
              <div key={s.title} className="kon-step">
                <div className="kon-step-num">{i + 1}</div>
                <h3>{s.title}</h3>
                <p>{s.body}</p>
                <p><code>{s.code}</code></p>
              </div>
            ))}
          </div>
        </section>

        <div className="kon-band" id="features">
          <section className="kon-section">
            <h2 className="kon-h2">Key features</h2>
            <p className="kon-sub">Modular by design, so you can swap in your own clients, retrieval settings and metrics.</p>
            <div className="kon-grid">
              {FEATURES.map((f) => (
                <div key={f.title} className="kon-card">
                  <div className="kon-icon"><Icon>{f.icon}</Icon></div>
                  <h3>{f.title}</h3>
                  <p>{f.body}</p>
                </div>
              ))}
            </div>
            <div className="kon-chips">
              {STRATEGIES.map((s) => <span key={s} className="kon-chip">{s}</span>)}
            </div>
          </section>
        </div>

        <section id="citation" className="kon-section">
          <h2 className="kon-h2">Citation</h2>
          <p className="kon-sub">If you use KnowOrNot in your work, please cite our paper.</p>
          <div className="kon-bib">
            <CopyButton text={BIBTEX} />
            <pre><code>{BIBTEX}</code></pre>
          </div>
        </section>
      </div>
    </Layout>
  );
}
