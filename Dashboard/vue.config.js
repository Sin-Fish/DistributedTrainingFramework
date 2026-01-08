const { defineConfig } = require('@vue/cli-service')

module.exports = defineConfig({
  transpileDependencies: [
    'element-plus'
  ],
  devServer: {
    port: 8080,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true
        // 不重写路径，保留 /api 前缀
      }
    }
  },
  css: {
    loaderOptions: {
      sass: {
        // 使用 @use 替代 @import
        additionalData: `@use "@/styles/variables" as vars;`
      }
    }
  }
})