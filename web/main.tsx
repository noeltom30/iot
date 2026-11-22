import { createRoot } from 'react-dom/client';
import { ProjectApp } from './project';
import './legacy.css';
import './project.css';
import './navigation.css';

createRoot(document.getElementById('root')!).render(<ProjectApp/>);
