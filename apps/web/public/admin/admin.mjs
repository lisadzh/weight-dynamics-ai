const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map((el) => [el.id, el]));
const base = '/api/v1/admin/users';
const sessionKey = 'weight-dynamics.access-token';
let menuToken = '';
let activeKind = '';
let recordEditor = null;
const limit = 20;
let token = '';
let offset = 0;
let filter = "";
let returnFocus = null;
let selected = null;
let busy = false;
const diaryFields = {
  calories_kcal: 'ккал', protein_g: 'білки, г', carbohydrates_g: 'вуглеводи, г', fat_g: 'жири, г',
  water_ml: 'вода, мл', steps: 'кроки', active_minutes: 'активність, хв',
  sleep_minutes: 'сон, хв', stress_level: 'стрес',
};

function status(message, error = false) {
  const target = selected && !ui.selected.hidden ? ui['account-status'] : ui.status;
  target.textContent = message;
  target.dataset.error = String(error);
}
function showLogin() {
  token = ''; offset = 0; selected = null; filter = ''; returnFocus = null;
  ui.search.reset();
  ui.entry.hidden = false;
  ui["home-link"].hidden = false;
  ui.login.hidden = false;
  ui.accounts.hidden = ui.logout.hidden = ui.selected.hidden = true;
  ui.rows.replaceChildren(); ui.records.replaceChildren(); ui.edit.reset(); ui.create.reset();
  ui['account-title'].textContent = '';
  ui['account-status'].textContent = ''; ui['profile-edit'].reset(); ui['delete-account'].reset();
  activeKind = ''; recordEditor = null;
}
async function request(path, { method = 'GET', body } = {}) {
  const nativeBody = body instanceof URLSearchParams || body instanceof FormData;
  const response = await fetch(path, {
    method, cache: 'no-store', signal: AbortSignal.timeout(15000),
    headers: {
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(body && !nativeBody ? { 'Content-Type': 'application/json' } : {}),
    },
    body: nativeBody ? body : body ? JSON.stringify(body) : undefined,
  });
  if (response.status === 401) {
    const expired = Boolean(token);
    showLogin();
    throw new Error(expired ? 'Сесія завершилася. Увійдіть знову.' : 'Перевірте пошту та пароль.');
  }
  if (response.status === 403) { showLogin(); throw new Error('Потрібен обліковий запис адміністратора.'); }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    const messages = {
      'Email is already registered.': 'Ця адреса вже використовується.',
      'Administrator accounts are managed offline.': 'Адміністративний акаунт можна змінювати лише на сервері.',
      'Deactivate the account before permanent deletion.': 'Для видалення спочатку деактивуйте обліковий запис.',
      'Confirmation email does not match the account.': 'Адреса для підтвердження не збігається.',
      'A daily health record already exists for this date.': 'На цю дату вже є запис у щоденнику.',
      'A weight measurement already exists at this time.': 'На цей час уже є вимірювання ваги.',
      'Record date cannot be in the future for the user’s timezone.': 'Дата запису не може бути в майбутньому.',
      "Record date cannot be in the future for the user's timezone.": 'Дата запису не може бути в майбутньому.',
      'An activity date is already imported.': 'Одна з дат уже імпортована. Перевірте наявні пакети.',
      'Invalid activity CSV.': 'Не вдалося прочитати файл. Перевірте формат файлу.',
      'Invalid source timezone.': 'Перевірте часовий пояс, наприклад Europe/Kyiv.',
      'Activity CSV cannot exceed 2 MiB.': 'Розмір файлу не може перевищувати 2 МіБ.',
    };
    throw new Error((typeof detail === 'string' && messages[detail]) ||
      (response.status === 404 ? 'Запис не знайдено. Оновіть список.' :
        response.status === 422 ? 'Перевірте поля, дату та припустимі значення.' :
          'Не вдалося виконати дію. Оновіть список і спробуйте ще раз.'));
  }
  return response.status === 204 ? null : response.json();
}

async function run(action) {
  if (busy) return;
  busy = true;
  status('Виконуємо…');
  try { await action(); }
  catch (error) {
    status(error instanceof TypeError || error.name === 'TimeoutError'
      ? 'Сервер не відповів. Перевірте стан перед повторенням дії.' : error.message, true);
  } finally { busy = false; }
}
const tabIds = { settings: 'settings', 'weight-measurements': 'weights', 'daily-health-records': 'diary', 'activity-imports': 'activity' };
const recordTitles = { 'weight-measurements': 'Вимірювання ваги', 'daily-health-records': 'Щоденні записи', 'activity-imports': 'Імпорти активності' };
const profileFields = ['display_name', 'birth_date', 'biological_sex', 'height_cm', 'timezone'];
function showSection(kind) {
  activeKind = kind;
  ui['settings-panel'].hidden = kind !== 'settings';
  for (const [section, id] of Object.entries(tabIds)) ui[id].setAttribute('aria-pressed', String(kind === section));
  ui.records.replaceChildren(); recordEditor = null;
}
function selectAccount(user, moveFocus = true) {
  selected = user;
  ui.selected.hidden = false;
  ui['account-title'].textContent = user.profile?.display_name || user.email;
  ui['account-note'].textContent = user.is_admin ? `${user.email} · Адміністративний акаунт. Зміни доступні з сервера.` : `${user.email} · ${user.is_active ? 'Активний' : 'Неактивний'}`;
  ui['account-status'].textContent = '';
  ui.edit.hidden = ui.danger.hidden = user.is_admin;
  ui['delete-account'].reset();
  if (moveFocus) ui.danger.open = false;
  ui['delete-account'].querySelector('button').disabled = user.is_active;
  ui['delete-account'].elements.confirm_email.disabled = user.is_active;
  ui.edit.elements.email.value = user.email;
  ui.edit.elements.active.checked = user.is_active;
  ui.edit.elements.password.value = '';
  for (const name of profileFields) {
    const field = ui['profile-edit'].elements[name];
    field.value = user.profile?.[name] ?? (name === 'timezone' ? 'UTC' : '');
    field.disabled = user.is_admin;
  }
  ui['profile-edit'].querySelector('button').hidden = user.is_admin;
  showSection('settings');
  if (moveFocus) ui['account-title'].focus();
}
function makeButton(label, action) {
  const button = document.createElement('button');
  button.type = 'button'; button.textContent = label;
  button.addEventListener('click', action);
  return button;
}
async function loadAccounts(start = offset, query = filter) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(start), q: query });
  const result = await request(`${base}?${params}`);
  filter = query;
  offset = start;
  ui.rows.replaceChildren();
  for (const user of result.items) {
    const row = ui.rows.insertRow();
    const account = row.insertCell();
    const email = document.createElement('strong');
    email.textContent = user.email; account.append(email);
    if (user.profile?.display_name) {
      const name = document.createElement('small');
      name.textContent = user.profile.display_name; account.append(name);
    }
    row.insertCell().textContent = user.is_admin ? 'Адміністратор' : 'Користувач';
    const badge = document.createElement('span');
    badge.className = `badge ${user.is_active ? '' : 'badge-inactive'}`;
    badge.textContent = user.is_active ? 'Активний' : 'Неактивний'; row.insertCell().append(badge);
    const open = makeButton('Відкрити', () => { if (!busy) { returnFocus = open; selectAccount(user); } });
    open.className = 'quiet'; open.setAttribute('aria-label', `Відкрити ${user.email}`);
    row.insertCell().append(open);
  }
  ui.page.textContent = result.items.length ? `${offset + 1} -- ${offset + result.items.length} із ${result.total}` : 'Записів немає';
  ui.prev.disabled = offset === 0;
  ui.next.disabled = offset + limit >= result.total;
  ui.accounts.hidden = ui.logout.hidden = false;
  ui.entry.hidden = true;
  ui["home-link"].hidden = true;
  ui.login.hidden = true;
}
const weightKind = 'weight-measurements';
const diaryKind = 'daily-health-records';
const activityKind = 'activity-imports';
const inputLimits = {
  calories_kcal: [0, 20000, .01], protein_g: [0, 2000, .01], carbohydrates_g: [0, 2000, .01],
  fat_g: [0, 2000, .01], water_ml: [0, 20000, 1], steps: [0, 200000, 1],
  active_minutes: [0, 1440, 1], sleep_minutes: [0, 1440, 1], stress_level: [1, 5, 1],
};
const activityFields = { lightly_active_minutes: 'Легка', moderately_active_minutes: 'Помірна', very_active_minutes: 'Інтенсивна', sedentary_minutes: 'Сидяча' };
function makeNode(tag, text = '', className = '') {
  const node = document.createElement(tag); node.textContent = text;
  if (className) node.className = className;
  return node;
}
function makeField(form, caption, name, type, value = '', options = {}) {
  const label = makeNode('label', caption);
  const input = document.createElement(type === 'textarea' ? 'textarea' : 'input');
  if (type !== 'textarea') input.type = type;
  input.name = name;
  if (type !== 'file') input.value = value ?? '';
  for (const [key, val] of Object.entries(options)) input[key] = val;
  label.append(input); form.append(label);
  return input;
}
function dateInZone(date, timeZone) {
  const parts = new Intl.DateTimeFormat('en-CA', { timeZone, year: 'numeric', month: '2-digit', day: '2-digit' }).formatToParts(date);
  return ['year', 'month', 'day'].map((type) => parts.find((part) => part.type === type).value).join('-');
}
function openEditor(kind, start, item = null) {
  if (!selected || selected.is_admin || busy) return;
  recordEditor?.remove();
  const targetId = selected.id;
  const zone = selected.profile?.timezone ?? 'UTC';
  const form = makeNode('form', '', 'record-editor');
  recordEditor = form;
  form.append(makeNode('h4', item ? 'Редагувати запис' : kind === activityKind ? 'Імпортувати файл' : 'Новий запис'));
  if (kind === weightKind) {
    makeField(form, 'Дата й час (UTC)', 'measured_at', 'datetime-local', new Date(item?.measured_at ?? Date.now()).toISOString().slice(0, 19), { required: true, step: 1 });
    makeField(form, 'Вага, кг', 'weight_kg', 'number', item?.weight_kg, { required: true, min: 20, max: 500, step: .01 });
  } else if (kind === diaryKind) {
    makeField(form, `Дата (${zone})`, 'record_date', 'date', item?.record_date ?? dateInZone(new Date(), zone), { required: true });
    for (const [key, label] of Object.entries(diaryFields)) {
      const [min, max, step] = inputLimits[key];
      makeField(form, label, key, 'number', item?.[key], { min, max, step });
    }
  } else {
    makeField(form, 'Файл активності', 'file', 'file', '', { required: true, accept: '.csv,text/csv' });
    makeField(form, 'Часовий пояс файлу', 'timezone_name', 'text', zone, { required: true, maxLength: 64 });
  }
  if (kind !== activityKind) makeField(form, 'Примітка', 'note', 'textarea', item?.note, { maxLength: 500, rows: 2 });
  const actions = makeNode('div', '', 'inline-actions');
  const submit = makeNode('button', kind === activityKind ? 'Імпортувати' : 'Зберегти');
  actions.append(submit, makeButton('Скасувати', () => { if (!busy) { form.remove(); recordEditor = null; ui[tabIds[kind]].focus(); } }));
  form.append(actions);
  ui.records.querySelector('.record-heading').after(form);
  form.querySelector('input').focus();
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (selected?.id !== targetId || activeKind !== kind) return;
    void run(async () => {
      const values = new FormData(form);
      let body = values;
      if (kind === weightKind) {
        const datetime = values.get('measured_at');
        const measured = item && new Date(item.measured_at).toISOString().slice(0, 19) === (datetime.length === 16 ? `${datetime}:00` : datetime)
          ? item.measured_at : new Date(`${datetime}Z`).toISOString();
        body = { measured_at: measured, weight_kg: values.get('weight_kg'), note: values.get('note') || null };
      } else if (kind === diaryKind) {
        body = { record_date: values.get('record_date'), note: values.get('note') || null };
        for (const key of Object.keys(diaryFields)) body[key] = values.get(key) === '' ? null : Number(values.get(key));
        if (Object.keys(diaryFields).every((key) => body[key] == null)) throw new Error('Вкажіть хоча б один показник щоденника.');
      }
      await request(`${base}/${targetId}/${kind}${item ? `/${item.id}` : ''}`, { method: item ? 'PATCH' : 'POST', body });
      await loadRecords(kind, item ? start : 0);
      status(kind === activityKind ? 'Пакет імпортовано.' : 'Запис збережено.');
    });
  });
}
async function loadActivityDays(batchId, parent, start = 0) {
  const result = await request(`${base}/${selected.id}/${activityKind}/${batchId}/days?limit=${limit}&offset=${start}`);
  parent.replaceChildren();
  for (const item of result.items) {
    const values = Object.entries(activityFields).map(([key, label]) => `${label}: ${item[key] == null ? 'не вказано' : `${item[key]} хв`}`);
    parent.append(makeNode('p', `${item.observation_date} · ${values.join(' · ')}`, 'record'));
  }
  const actions = makeNode('div', '', 'inline-actions');
  if (start > 0) actions.append(makeButton('Попередні дні', () => run(() => loadActivityDays(batchId, parent, Math.max(0, start - limit)))));
  if (start + limit < result.total) actions.append(makeButton('Наступні дні', () => run(() => loadActivityDays(batchId, parent, start + limit))));
  parent.append(actions); status('Дні імпорту завантажено.');
}
async function loadRecords(kind, start = 0) {
  if (!selected) return;
  const targetId = selected.id;
  const result = await request(`${base}/${targetId}/${kind}?limit=${limit}&offset=${start}`);
  if (start > 0 && result.items.length === 0) return loadRecords(kind, Math.max(0, start - limit));
  showSection(kind);
  const heading = makeNode('div', '', 'record-heading');
  heading.append(makeNode('h3', recordTitles[kind]));
  if (!selected.is_admin) heading.append(makeButton(kind === activityKind ? '+ Імпортувати файл' : '+ Додати запис', () => openEditor(kind, start)));
  ui.records.append(heading);
  if (kind === activityKind) ui.records.append(makeNode('p', 'Якщо файл помилковий, видаліть його пакет і завантажте виправлений файл.', 'account-note'));
  if (!result.items.length) ui.records.append(makeNode('p', 'Записів немає.', 'record'));
  for (const item of result.items) {
    const row = makeNode('article', '', 'record-row');
    const label = kind === weightKind
      ? `${new Date(item.measured_at).toLocaleString('uk-UA', { timeZone: selected.profile?.timezone ?? 'UTC' })} · ${item.weight_kg} кг`
      : kind === diaryKind ? item.record_date : `${item.source_name} · ${item.source_rows} дн.`;
    const info = makeNode('div', '', 'record-info');
    info.append(makeNode('strong', label));
    if (kind === diaryKind) info.append(makeNode('p', Object.entries(diaryFields).filter(([key]) => item[key] != null).map(([key, field]) => `${field}: ${item[key]}`).join(' · ')));
    if (kind === activityKind) info.append(makeNode('p', `${item.timezone_name} · ${item.source_kind === 'synthetic_demo' ? 'Штучні дані' : 'Дані пристрою'}`));
    if (item.note) info.append(makeNode('p', item.note, 'account-note'));
    const actions = makeNode('div', '', 'inline-actions');
    const days = makeNode('div', '', 'batch-days');
    if (kind === activityKind) actions.append(makeButton('Показати дні', () => run(() => loadActivityDays(item.id, days))));
    else if (!selected.is_admin) actions.append(makeButton('Редагувати', () => openEditor(kind, start, item)));
    if (!selected.is_admin) {
      const remove = makeButton('Видалити', () => {
        if (busy || !window.confirm(`Видалити без можливості відновлення: ${label}?`)) return;
        void run(async () => {
          await request(`${base}/${targetId}/${kind}/${item.id}`, { method: 'DELETE' });
          await loadRecords(kind, start); status('Запис видалено.');
        });
      });
      remove.className = 'quiet danger-text'; actions.append(remove);
    }
    row.append(info, actions, days); ui.records.append(row);
  }
  const controls = makeNode('div', '', 'pager');
  if (start > 0) controls.append(makeButton('Попередні записи', () => run(() => loadRecords(kind, Math.max(0, start - limit)))));
  if (start + limit < result.total) controls.append(makeButton('Наступні записи', () => run(() => loadRecords(kind, start + limit))));
  ui.records.append(controls); status('Історію завантажено.');
}
ui.login.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => {
    const form = new FormData(ui.login);
    const result = await request('/api/v1/auth/login', { method: 'POST', body: new URLSearchParams({ username: form.get('email'), password: form.get('password') }) });
    token = result.access_token;
    try { await loadAccounts(0); } catch (error) { showLogin(); throw error; }
    try { sessionStorage.setItem(sessionKey, token); menuToken = token; } catch { /* Continue without restoring on refresh. */ }
    ui.login.reset(); status('Вхід виконано.');
  });
});
ui.logout.addEventListener('click', () => {
  if (busy) return;
  try { if (menuToken && sessionStorage.getItem(sessionKey) === menuToken) sessionStorage.removeItem(sessionKey); } catch { /* Storage may be disabled. */ }
  menuToken = ''; showLogin(); status('Ви вийшли.'); ui.login.elements.email.focus();
});
ui.refresh.addEventListener('click', () => run(async () => { await loadAccounts(); status('Список оновлено.'); }));
ui.prev.addEventListener('click', () => run(async () => { await loadAccounts(Math.max(0, offset - limit)); status('Список оновлено.'); }));
ui.next.addEventListener('click', () => run(async () => { await loadAccounts(offset + limit); status('Список оновлено.'); }));
ui.create.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => {
    const data = new FormData(ui.create);
    await request(base, { method: 'POST', body: { email: data.get('email'), password: data.get('password'), profile: { display_name: String(data.get('display_name')).trim() || null } } });
    ui.create.reset(); await loadAccounts(0); status('Обліковий запис створено.');
  });
});
ui.edit.addEventListener('submit', (event) => {
  event.preventDefault();
  if (!selected || busy) return;
  const active = ui.edit.elements.active.checked;
  if (!active && selected.is_active && !window.confirm('Деактивувати обліковий запис? Користувач втратить доступ.')) return;
  void run(async () => {
    const password = ui.edit.elements.password.value;
    const user = await request(`${base}/${selected.id}`, { method: 'PATCH', body: { email: ui.edit.elements.email.value, is_active: active, ...(password ? { password } : {}) } });
    selectAccount(user, false); await loadAccounts(); status('Зміни збережено.');
  });
});
ui.weights.addEventListener('click', () => run(() => loadRecords('weight-measurements')));
ui.diary.addEventListener('click', () => run(() => loadRecords('daily-health-records')));

ui.search.addEventListener('submit', (event) => {
  event.preventDefault();
  void run(async () => { await loadAccounts(0, ui.search.elements.q.value.trim()); status('Результати пошуку оновлено.'); });
});
ui['clear-search'].addEventListener('click', () => run(async () => {
  await loadAccounts(0, ''); ui.search.reset(); status('Пошук скинуто.');
}));
ui['close-account'].addEventListener('click', () => {
  if (busy) return;
  ui['profile-edit'].reset(); ui['delete-account'].reset(); ui['account-status'].textContent = '';
  selected = null; ui.selected.hidden = true; ui.records.replaceChildren();
  ui['account-title'].textContent = ''; ui.edit.reset();
  (returnFocus?.isConnected ? returnFocus : ui.refresh).focus(); returnFocus = null;
});

ui.settings.addEventListener('click', () => { if (!busy) showSection('settings'); });
ui.activity.addEventListener('click', () => run(() => loadRecords(activityKind)));
ui['profile-edit'].addEventListener('submit', (event) => {
  event.preventDefault();
  if (!selected || selected.is_admin) return;
  void run(async () => {
    const data = new FormData(ui['profile-edit']);
    const body = Object.fromEntries(profileFields.map((name) => [name, data.get(name)?.trim() || null]));
    const profile = await request(`${base}/${selected.id}/profile`, { method: 'PATCH', body });
    selectAccount({ ...selected, profile }, false); await loadAccounts(); status('Профіль збережено.');
  });
});
ui['delete-account'].addEventListener('submit', (event) => {
  event.preventDefault();
  if (busy || !selected || selected.is_admin || selected.is_active) return;
  const confirm_email = ui['delete-account'].elements.confirm_email.value.trim();
  if (confirm_email.toLowerCase() !== selected.email.toLowerCase()) { status('Введена адреса не збігається з поштою акаунта.', true); return; }
  void run(async () => {
    await request(`${base}/${selected.id}`, { method: 'DELETE', body: { confirm_email } });
    ui['delete-account'].reset(); ui['profile-edit'].reset(); ui.edit.reset();
    ui.selected.hidden = true; ui.records.replaceChildren(); selected = null; returnFocus = null;
    await loadAccounts(0); ui.refresh.focus(); status('Акаунт і пов’язані записи видалено.');
  });
});
try { token = sessionStorage.getItem(sessionKey) || ''; } catch { /* A fresh login is available. */ }
if (token) {
  menuToken = token;
  void run(async () => {
    try { await loadAccounts(0); status('Сесію адміністратора відновлено.'); }
    catch (error) { token = ''; menuToken = ''; if (!ui.login.hidden) throw error; }
  });
}
