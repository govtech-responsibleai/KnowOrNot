import {themes as prismThemes} from 'prism-react-renderer';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';

const PAPER_URL = 'https://arxiv.org/abs/2505.13545';
const BLOG_URL = 'https://blog.ai.gov.sg/does-your-llm-know-when-to-say-i-dont-know/';
const GITHUB_URL = 'https://github.com/govtech-responsibleai/KnowOrNot';
const HOME_URL = 'https://govtech-responsibleai.github.io/KnowOrNot/';

const config: Config = {
  title: 'KnowOrNot Docs',
  tagline:
    'Build your own evaluation data and pipelines to test whether LLMs know when to abstain.',
  favicon: 'img/favicon.svg',

  url: 'https://govtech-responsibleai.github.io',
  baseUrl: '/KnowOrNot/docs/',

  organizationName: 'govtech-responsibleai',
  projectName: 'KnowOrNot',

  onBrokenLinks: 'throw',
  trailingSlash: true,

  i18n: {defaultLocale: 'en', locales: ['en']},

  customFields: {PAPER_URL, BLOG_URL, GITHUB_URL},

  presets: [
    [
      'classic',
      {
        docs: {
          sidebarPath: './sidebars.ts',
          routeBasePath: '/',
          editUrl: `${GITHUB_URL}/tree/main/website/docs-site/`,
        },
        blog: false,
        theme: {customCss: './src/css/custom.css'},
      } satisfies Preset.Options,
    ],
  ],

  themeConfig: {
    colorMode: {defaultMode: 'light', respectPrefersColorScheme: true},
    navbar: {
      title: 'KnowOrNot',
      logo: {alt: 'KnowOrNot', src: 'img/favicon.svg', href: HOME_URL, target: '_self'},
      items: [
        {href: GITHUB_URL, label: 'GitHub', position: 'right'},
      ],
    },
    footer: {
      copyright: 'Copyright GovTech AI Practice. Licensed under CC BY 4.0.',
    },
    prism: {
      theme: prismThemes.github,
      darkTheme: prismThemes.dracula,
      additionalLanguages: ['bash'],
    },
  } satisfies Preset.ThemeConfig,
};

export default config;
