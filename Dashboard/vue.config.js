const { defineConfig } = require('@vue/cli-service')

module.exports = defineConfig({
  transpileDependencies: [
    'element-plus'
  ],
  devServer: {
    port: 8080,
    proxy: {
      // 训练服务器 API (端口 8000)
      '/api/training': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        pathRewrite: {
          '^/api/training': '/api/training'
        }
      },
      '/api/system': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        pathRewrite: {
          '^/api/system': '/api/system'
        }
      },
      '/api/client': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        pathRewrite: {
          '^/api/client': '/api/client'
        }
      },
      '/api/data': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        pathRewrite: {
          '^/api/data': '/api/data'
        }
      },
      '/api/model': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        pathRewrite: {
          '^/api/model': '/api/model'
        }
      },
      '/health': {
        target: 'http://localhost:8000',
        changeOrigin: true
      },
      // 进程管理服务 API (端口 8001)
      '/api/process': {
        target: 'http://localhost:8001',
        changeOrigin: true,
        pathRewrite: {
          '^/api/process': '/api/process'
        }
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