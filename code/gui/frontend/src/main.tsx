import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'
import 'reactflow/dist/style.css'
/* "visual theme - loaded last so it overrides the base styles above" */
import './theme.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)
