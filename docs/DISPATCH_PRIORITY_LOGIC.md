# Sarpa Raksha: who gets the case (hospital priority logic)

This describes how an SOS is shared with hospitals and which hospital is allowed to accept it.

## 1. The SOS goes to every eligible hospital

When the victim presses **SOS**, the case is broadcast at once to the nearest eligible hospitals
(antivenom in stock **and** an ambulance ready; adaptive radius 15 → 25 → 40 → 60 km, at least 5,
at most 9) and to the forest-ranger unit. The victim immediately sees this list with a **Call**
button for each hospital and for the rangers.

## 2. Everyone keeps receiving the information

Every alerted hospital sees the **same live case** and keeps receiving everything the victim's app
sends afterwards (wound photo, snake photo or description, symptoms, bite location). Calling one
hospital does **not** stop the others from receiving information.

## 3. The hospital the victim calls gets priority (the "lock")

- If the victim taps **Call** on a hospital, that hospital becomes the **priority hospital** for the
  case. It is shown with a ⭐ to the victim and to every hospital.
- Only the **first** hospital the victim calls is locked in. Calling another hospital later is
  recorded, but it does not move the priority while the first hospital is still deciding.
- While the priority is active, **only the priority hospital can Accept**. The other hospitals still
  see the full case, but their Accept button is disabled with the message
  "The victim called <hospital>; they have the first right to accept."

## 4. If the priority hospital does not take the case, it opens to everyone

The priority is released, and **any** alerted hospital may accept from its own hospital screen, when:

1. the priority hospital presses **Decline**, or
2. the priority hospital does not respond within **2 minutes** of the victim's call.

After a release, the victim may call another hospital, which then becomes the new priority hospital
under the same rules.

## 5. After acceptance (unchanged)

The first permitted hospital to press **Accept** takes the case; the others are marked *closed*.
The accepting hospital then confirms the ambulance, and the victim's screen shows **Connected** with
that hospital's number. If no hospital calls or is called, the case simply works first-come,
first-served among all alerted hospitals, as before.

## 6. Where this is implemented

| Part | File |
|---|---|
| Priority rules (call, accept, decline, 2-minute release) | `app/sarpa-raksha/backend/lib/sarpaStore.js` (`callHospital`, `respondIncident`, `priorityActive`) |
| API: `POST /api/sarpa/dispatch/:id/call` | `app/sarpa-raksha/backend/routes/sarpaRoutes.js` |
| Victim: tapping **Call** records the priority | `app/sarpa-raksha/frontend/src/App.js` (`callHospital`) |
| Hospital screen: ⭐ banner, disabled Accept, full alerted-hospitals list | `app/sarpa-raksha/frontend/src/App.js` (hospital console) |
| Offline (same-device) mode applies the same rules | `app/sarpa-raksha/frontend/src/App.js` (`hospitalRespond`, `callHospital`) |
