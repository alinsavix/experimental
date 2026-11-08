import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import vuetify from 'vite-plugin-vuetify'
import { viteSingleFile } from 'vite-plugin-singlefile'

// "single" mode (vite build --mode single) inlines everything into one
// self-contained dist-single/index.html that works from file:// URLs.
export default defineConfig(({ mode }) => ({
  base: './',
  plugins: [
    vue(),
    vuetify({ autoImport: true }),
    {
      name: 'woff2-only',
      enforce: 'pre',
      transform(code, id) {
        if ((id.includes('@fontsource') || id.includes('@mdi/font')) && id.endsWith('.css')) {
          return code
            // IE-only preamble: src: url(...eot);
            .replace(/src:\s*url\([^)]*\.eot[^)]*\);/g, '')
            // non-woff2 fallbacks in src lists
            .replace(/url\([^)]*\)\s*format\((['"])embedded-opentype\1\),\s*/g, '')
            .replace(/,\s*url\([^)]*\)\s*format\((['"])(?:woff|truetype)\1\)/g, '')
        }
      },
      generateBundle(_, bundle) {
        for (const key of Object.keys(bundle)) {
          if (/\.(woff|ttf|eot)$/.test(key)) delete bundle[key]
        }
      },
    },
    ...(mode === 'single' ? [viteSingleFile()] : []),
  ],
  build: mode === 'single' ? { outDir: 'dist-single' } : {},
}))
