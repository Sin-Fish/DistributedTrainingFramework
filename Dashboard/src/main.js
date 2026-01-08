import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import router from './router'
import store from './store'
import App from './App.vue'

// 创建根应用
const app = createApp(App)

app.use(store)
app.use(router)
app.use(ElementPlus)

app.mount('#app')