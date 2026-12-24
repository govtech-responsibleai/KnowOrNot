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
      items: [
        {href: HOME_URL, label: 'Home', position: 'right'},
        {type: 'docSidebar', sidebarId: 'docsSidebar', position: 'right', label: 'Docs'},
        {href: PAPER_URL, label: 'Paper', position: 'right'},
        {href: BLOG_URL, label: 'Blog', position: 'right'},
        {href: GITHUB_URL, label: 'GitHub', position: 'right'},
      ],
    },
    footer: {
      style: 'dark',
      logo: {
        alt: 'GovTech Singapore',
        src: 'img/govtech-inline-white.svg',
        href: 'https://www.tech.gov.sg',
        width: 170,
      },
      links: [
        {
          title: 'Docs',
          items: [
            {label: 'Overview', to: '/'},
            {label: 'Installation', to: '/getting-started/installation'},
            {label: 'Quickstart', to: '/getting-started/quickstart'},
          ],
        },
        {
          title: 'Project',
          items: [
            {label: 'Paper', href: PAPER_URL},
            {label: 'Blog', href: BLOG_URL},
            {label: 'GitHub', href: GITHUB_URL},
          ],
        },
        {
          title: 'More like this',
          items: [
            {label: 'GovTech Responsible AI', href: 'https://github.com/govtech-responsibleai'},
            {label: 'Kaleidoscope', href: 'https://govtech-responsibleai.github.io/kaleidoscope/'},
          ],
        },
      ],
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
