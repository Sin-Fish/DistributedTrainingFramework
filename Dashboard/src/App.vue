<template>
  <div id="app">
    <el-container>
      <!-- 头部 -->
      <el-header class="header">
        <h1>分布式训练监控面板</h1>
      </el-header>
      
      <!-- 主体内容 -->
      <el-main class="main-content">
        <router-view />
      </el-main>
    </el-container>
  </div>
</template>

<script>
export default {
  name: 'App'
}
</script>

<style lang="scss">
@use "@/styles/variables" as vars;

#app {
  font-family: Avenir, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  color: #2c3e50;
  min-height: 100vh;
}

.header {
  background-color: #{vars.$primary-color};
  color: white;
  display: flex;
  align-items: center;
  
  h1 {
    margin: 0;
    font-size: 1.5rem;
  }
}

.main-content {
  padding: vars.$base-spacing;
}
</style>